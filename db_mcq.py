import os
import json
import sqlite3
import re
import difflib
import math
import asyncio
import time
import unicodedata
import httpx
from datetime import datetime
from typing import Annotated, List, Literal, Optional
from io import BytesIO, StringIO
from pypdf import PdfReader
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, Query, HTTPException, status, Response
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
load_dotenv()

app = FastAPI(title="Quiz Generator API", version="1.3.2")

ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "ALLOWED_ORIGINS",
        "https://mcq-generator-frontend-psi.vercel.app,http://127.0.0.1:5500,http://localhost:5500",
    ).split(",")
    if o.strip()
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
DB_FILE = os.getenv("DB_FILE_PATH", "quiz.db")


LIVE_DB_API_URL = os.getenv("LIVE_DB_API_URL")
LIVE_DB_API_TOKEN = os.getenv("LIVE_DB_API_TOKEN")

LIVE_DB_CONTENT_TYPE = os.getenv("LIVE_DB_CONTENT_TYPE", "json").strip().lower()

GEMINI_CONCURRENCY = int(os.getenv("GEMINI_CONCURRENCY", "6"))

GEMINI_MAX_RETRIES_PER_KEY = int(os.getenv("GEMINI_MAX_RETRIES_PER_KEY", "1"))
GEMINI_DAILY_COOLDOWN_SECONDS = int(os.getenv("GEMINI_DAILY_COOLDOWN_SECONDS", str(6 * 60 * 60)))
GEMINI_THINKING_BUDGET = int(os.getenv("GEMINI_THINKING_BUDGET", "0"))

PUSH_CONCURRENCY = int(os.getenv("PUSH_CONCURRENCY", "8"))

EXAM_TYPE_MAP = {"daily": "daily", "schedule": "schedule", "online": "online"}

QUESTION_COLUMNS = (
    "id, dy_ques_id, dy_code, ln_code, dy_order, dy_pattern, dy_seconds, "
    "dy_question, dy_image_name, dy_ans_1, dy_ans_2, dy_ans_3, dy_ans_4, "
    "dy_correct_ans, dy_explain, dy_explain_image_name, created_at, updated_at, "
    "subject, standard, board, file_key, difficulty"
)
BASE_SELECT_QUERY = f"SELECT {QUESTION_COLUMNS} FROM quiz_questions WHERE 1=1"
FILTER_FILE_KEY = " AND file_key = ?"
FILTER_SEARCH = (
    " AND (LOWER(file_key) LIKE ? OR LOWER(dy_ques_id) LIKE ? "
    "OR LOWER(subject) LIKE ? OR LOWER(standard) LIKE ?)"
)
FILTER_STANDARD = " AND LOWER(standard) = ?"
FILTER_SUBJECT = " AND LOWER(subject) = ?"
ORDER_BY_SEQUENCE = " ORDER BY CAST(dy_order AS INTEGER) ASC"


def get_db():

    conn = sqlite3.connect(DB_FILE, check_same_thread=False, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=30000;")
    return conn


def init_db():
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS quiz_questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dy_ques_id VARCHAR(15) NOT NULL,
                dy_code VARCHAR(15) NOT NULL,
                ln_code VARCHAR(10) NOT NULL,
                dy_order VARCHAR(10) NOT NULL,
                dy_pattern VARCHAR(10),
                dy_seconds INTEGER,
                dy_question TEXT NOT NULL,
                dy_image_name VARCHAR(50),
                dy_ans_1 TEXT NOT NULL,
                dy_ans_2 TEXT NOT NULL,
                dy_ans_3 TEXT NOT NULL,
                dy_ans_4 TEXT NOT NULL,
                dy_correct_ans VARCHAR(20) NOT NULL,
                dy_explain TEXT NOT NULL,
                dy_explain_image_name VARCHAR(50),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT NULL,
                subject VARCHAR(50),
                standard VARCHAR(10),
                board VARCHAR(50),
                file_key VARCHAR(100),
                difficulty VARCHAR(10)
            )
        """)
        try:
            cursor.execute("ALTER TABLE quiz_questions ADD COLUMN difficulty VARCHAR(10)")
            conn.commit()
        except sqlite3.OperationalError:
            pass
        try:
            cursor.execute("ALTER TABLE quiz_questions ADD COLUMN dy_ques_prefix VARCHAR(20)")
            conn.commit()
        except sqlite3.OperationalError:
            pass
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS live_push_log (
                dy_ques_id VARCHAR(15) NOT NULL,
                exam_type VARCHAR(20) NOT NULL,
                live_ques_id VARCHAR(30),
                status VARCHAR(10) NOT NULL,
                response_detail TEXT,
                pushed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (dy_ques_id, exam_type)
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS generation_jobs (
                job_id VARCHAR(80) PRIMARY KEY,
                status VARCHAR(10) NOT NULL,
                progress TEXT,
                result TEXT,
                error TEXT,
                error_status_code INTEGER,
                created_at REAL NOT NULL
            )
        """)
        conn.commit()


init_db()


def _mark_orphaned_jobs_as_errored():
    """
    Runs once at process startup. Any job still marked 'running' at this point
    belonged to a previous process instance that died (crash, redeploy, or --
    most commonly on Render's free tier -- the instance spinning down from
    inactivity and restarting fresh). Those jobs can never finish, so we mark
    them as errored immediately with a clear message instead of leaving the
    frontend polling forever or hitting a confusing "Unknown or expired job_id".
    """
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE generation_jobs SET status = 'error', error = ?, error_status_code = 503 "
            "WHERE status = 'running'",
            ("The server restarted while this job was still running (this commonly happens on "
             "Render's free tier when the instance spins down from inactivity mid-job). "
             "Please start the generation again.",)
        )
        conn.commit()


_mark_orphaned_jobs_as_errored()


class QuestionItem(BaseModel):
    dy_question: str = Field(description="The main question text")
    dy_ans_1: str = Field(description="Option 1")
    dy_ans_2: str = Field(description="Option 2")
    dy_ans_3: str = Field(description="Option 3")
    dy_ans_4: str = Field(description="Option 4")
    dy_correct_ans: str = Field(description="The correct answer matching one of options or numeric index 1-4")
    dy_explain: str = Field(description="A short, standalone factual explanation of ONLY why the correct answer is correct -- no mention of the source text/book/page, and no discussion of the wrong options")


class QuestionList(BaseModel):
    questions: List[QuestionItem] = Field(default_factory=list)


def build_question_filter_query(file_key, search, standard, subject):
    query = BASE_SELECT_QUERY
    params = []
    if file_key:
        query += FILTER_FILE_KEY
        params.append(file_key)
    elif search:
        s_val = f"%{search.strip().lower()}%"
        query += FILTER_SEARCH
        params.extend([s_val, s_val, s_val, s_val])
    if standard and not file_key:
        query += FILTER_STANDARD
        params.append(standard.strip().lower())
    if subject and not file_key:
        query += FILTER_SUBJECT
        params.append(subject.strip().lower())
    query += ORDER_BY_SEQUENCE
    return query, params


def fetch_filtered_rows(file_key, search, standard, subject):
    """
    NOTE: intentionally has NO row limit — if a file_key has 150 questions,
    all 150 rows come back here. This is what push_to_live below pushes.
    """
    query, params = build_question_filter_query(file_key, search, standard, subject)
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(query, params)
        return cursor.fetchall()


def build_heading(row) -> str:
    return f"(File Group: {row[21]} | Lang: {row[3]})"


def row_to_compact_dict(row) -> dict:
    return {
        "id": row[0], "dy_ques_id": row[1], "dy_code": row[2], "ln_code": row[3],
        "dy_order": row[4], "dy_pattern": row[5], "dy_seconds": row[6],
        "question_text": row[7], "dy_image_name": row[8],
        "options": [row[9], row[10], row[11], row[12]],
        "correct_answer": row[13], "explanation": row[14], "dy_explain_image_name": row[15],
        "created_at": row[16], "updated_at": row[17], "subject": row[18], "standard": row[19],
        "board": row[20], "file_key": row[21],
        "difficulty": row[22] if len(row) > 22 else None,
    }


def row_to_clean_download_dict(row) -> dict:
    return {
        "dy_ques_id": row[1], "dy_code": row[2], "ln_code": row[3], "dy_order": row[4],
        "dy_pattern": row[5], "dy_seconds": row[6], "dy_question": row[7], "dy_image_name": row[8],
        "dy_ans_1": row[9], "dy_ans_2": row[10], "dy_ans_3": row[11], "dy_ans_4": row[12],
        "dy_correct_ans": row[13], "dy_explain": row[14], "dy_explain_image_name": row[15],
        "created_at": row[16], "updated_at": row[17],
    }


def build_filename_base(file_key, search) -> str:
    if file_key:
        return file_key.replace(" ", "_").replace("-", "").lower()
    if search:
        return f"search_{search}"
    return "all_questions"


def row_to_live_payload(row, exam_type, exam_code=None) -> dict:
    return {
        "examType": EXAM_TYPE_MAP[exam_type], "examCode": exam_code or row[2], "quesId": row[1],
        "lnCode": row[3], "qsOrder": int(row[4]) if str(row[4]).isdigit() else row[4],
        "qsPattern": int(row[5]) if row[5] is not None else 1, "qsSeconds": row[6],
        "qsQuestion": row[7], "option1": row[9], "option2": row[10], "option3": row[11], "option4": row[12],
        "crtAns": int(row[13]) if str(row[13]).isdigit() else row[13], "qsExplain": row[14],
    }


def dict_to_live_payload(q, exam_type, exam_code=None) -> dict:
    correct_raw = str(q.get("dy_correct_ans", "")).strip()
    order_raw = q.get("dy_order")
    return {
        "examType": EXAM_TYPE_MAP[exam_type], "examCode": exam_code or q.get("dy_code"),
        "quesId": q.get("dy_ques_id"), "lnCode": q.get("ln_code") or "LN02",
        "qsOrder": int(order_raw) if str(order_raw).isdigit() else order_raw,
        "qsPattern": int(q.get("dy_pattern", 1)) if str(q.get("dy_pattern", 1)).isdigit() else 1,
        "qsSeconds": q.get("dy_seconds", 18), "qsQuestion": q.get("dy_question"),
        "option1": q.get("dy_ans_1"), "option2": q.get("dy_ans_2"),
        "option3": q.get("dy_ans_3"), "option4": q.get("dy_ans_4"),
        "crtAns": int(correct_raw) if correct_raw.isdigit() else correct_raw,
        "qsExplain": q.get("dy_explain"),
    }


PUSH_RETRY_ATTEMPTS = int(os.getenv("PUSH_RETRY_ATTEMPTS", "3"))
PUSH_RETRY_BACKOFF_SECONDS = float(os.getenv("PUSH_RETRY_BACKOFF_SECONDS", "1.5"))
FAILURE_FLAG_KEYS = ("success", "ok", "status", "isSuccess", "error")
POSITIVE_SIGNAL_KEYS = ("success", "ok", "isSuccess", "id", "quesId", "data", "insertedId", "_id")
REQUIRE_POSITIVE_PUSH_SIGNAL = os.getenv("REQUIRE_POSITIVE_PUSH_SIGNAL", "false").strip().lower() == "true"


def _body_indicates_failure(detail) -> Optional[str]:
    if not isinstance(detail, dict):
        return None
    for key in FAILURE_FLAG_KEYS:
        if key not in detail:
            continue
        val = detail[key]
        if key == "error" and val:
            return f"response contained an 'error' field: {val}"
        if key in ("success", "ok", "isSuccess") and isinstance(val, bool) and val is False:
            return f"response field '{key}' was false"
        if key == "status" and isinstance(val, str) and val.strip().lower() in ("fail", "failed", "error", "false", "0"):
            return f"response field 'status' was '{val}'"
    if REQUIRE_POSITIVE_PUSH_SIGNAL and not any(k in detail for k in POSITIVE_SIGNAL_KEYS):
        return "response body had no recognizable success indicator (id/success/data) -- treating as unverified, not a confirmed push"
    return None


async def post_question_to_live_db(client: httpx.AsyncClient, payload: dict):
    last_ok, last_detail = False, "No attempt made."
    for attempt in range(1, PUSH_RETRY_ATTEMPTS + 1):
        try:
            if LIVE_DB_CONTENT_TYPE == "form":
                resp = await client.post(LIVE_DB_API_URL, data=payload,
                    headers={"Authorization": f"Bearer {LIVE_DB_API_TOKEN}"}, timeout=25.0)
            else:
                resp = await client.post(LIVE_DB_API_URL, json=payload,
                    headers={"Authorization": f"Bearer {LIVE_DB_API_TOKEN}", "Content-Type": "application/json"}, timeout=25.0)
            try:
                detail = resp.json()
            except Exception:
                detail = resp.text
            print(f"[live-push] quesId={payload.get('quesId')} content_type={LIVE_DB_CONTENT_TYPE} "
                  f"status={resp.status_code} sent={json.dumps(payload, ensure_ascii=False)[:300]} "
                  f"received={str(detail)[:300]}")
            http_ok = 200 <= resp.status_code < 300
            failure_reason = _body_indicates_failure(detail) if http_ok else None
            if http_ok and not failure_reason:
                return True, detail
            reason = failure_reason or f"HTTP {resp.status_code}"
            last_ok, last_detail = False, {"reason": reason, "response": detail, "attempt": attempt}
            print(f"[live-push] attempt {attempt}/{PUSH_RETRY_ATTEMPTS} failed for quesId={payload.get('quesId')}: {reason}")
            if resp.status_code in (429, 500, 502, 503, 504) or failure_reason:
                if attempt < PUSH_RETRY_ATTEMPTS:
                    await asyncio.sleep(PUSH_RETRY_BACKOFF_SECONDS * attempt)
                    continue
            break
        except httpx.RequestError as e:
            last_ok, last_detail = False, f"Network error contacting live DB (attempt {attempt}): {str(e)}"
            print(f"[live-push] {last_detail}")
            if attempt < PUSH_RETRY_ATTEMPTS:
                await asyncio.sleep(PUSH_RETRY_BACKOFF_SECONDS * attempt)
                continue
            break
    return last_ok, last_detail


def fetch_rows_by_dy_ques_ids(dy_ques_ids: List[str]):
    if not dy_ques_ids:
        return []
    placeholders = ",".join("?" for _ in dy_ques_ids)
    query = BASE_SELECT_QUERY + f" AND dy_ques_id IN ({placeholders})" + ORDER_BY_SEQUENCE
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(query, dy_ques_ids)
        return cursor.fetchall()


def get_already_pushed(dy_ques_ids: List[str], exam_type: str) -> set:
    if not dy_ques_ids:
        return set()
    placeholders = ",".join("?" for _ in dy_ques_ids)
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            f"SELECT dy_ques_id FROM live_push_log WHERE exam_type = ? AND status = 'success' AND dy_ques_id IN ({placeholders})",
            [exam_type, *dy_ques_ids]
        )
        return {r[0] for r in cursor.fetchall()}


def find_existing_group_by_code(dy_code: str):
    """
    File grouping is keyed purely on dy_code now: every question generated
    under the same dy_code lands in the same file (file_key == dy_code),
    and a different dy_code always creates/uses a separate file -- even if
    board/standard/subject are identical.
    """
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT file_key, board, standard, subject FROM quiz_questions "
            "WHERE dy_code = ? ORDER BY created_at ASC LIMIT 1",
            (dy_code,)
        )
        return cursor.fetchone()


def log_push_result(dy_ques_id, exam_type, live_ques_id, ok, detail) -> None:
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO live_push_log (dy_ques_id, exam_type, live_ques_id, status, response_detail, pushed_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(dy_ques_id, exam_type) DO UPDATE SET
                live_ques_id = excluded.live_ques_id, status = excluded.status,
                response_detail = excluded.response_detail, pushed_at = excluded.pushed_at
            """,
            (dy_ques_id, exam_type, live_ques_id, "success" if ok else "failed",
             json.dumps(detail, ensure_ascii=False) if not isinstance(detail, str) else detail,
             datetime.now().isoformat())
        )
        conn.commit()


class PushToLiveRequest(BaseModel):
    exam_type: Literal["daily", "schedule", "online"]
    file_key: Optional[str] = None
    dy_ques_ids: Optional[List[str]] = None
    exam_code: Optional[str] = None
    force: bool = False


TAMIL_CHAR_RE = re.compile(r'[\u0B80-\u0BFF]')
LATIN_CHAR_RE = re.compile(r'[A-Za-z]')


def detect_language(text: str) -> str:
    tamil_chars = len(TAMIL_CHAR_RE.findall(text))
    latin_chars = len(LATIN_CHAR_RE.findall(text))
    total_letters = tamil_chars + latin_chars
    if total_letters == 0:
        return "LN02"
    return "LN01" if (tamil_chars / total_letters) > 0.5 else "LN02"


def normalize_correct_answer(correct_ans, opt1, opt2, opt3, opt4) -> str:
    cleaned = correct_ans.strip()
    upper_val = cleaned.upper()
    mapping = {'A': '1', 'B': '2', 'C': '3', 'D': '4', '1': '1', '2': '2', '3': '3', '4': '4'}
    if upper_val in mapping:
        return mapping[upper_val]
    options = [opt1.strip(), opt2.strip(), opt3.strip(), opt4.strip()]
    for idx, opt in enumerate(options, 1):
        if cleaned.lower() == opt.lower():
            return str(idx)
    return "1"


def clean_text_for_comparison(text: str) -> str:
    return re.sub(r'\s+', ' ', re.sub(r'[^\w\s]', '', text.lower())).strip()


class DedupState:
    def __init__(self, global_pairs, file_pairs, similarity_threshold: float = 0.80):
        self.similarity_threshold = similarity_threshold
        self.global_exact = {clean_text_for_comparison(text): q_id for q_id, text in global_pairs}
        self.file_norm = [(q_id, clean_text_for_comparison(text)) for q_id, text in file_pairs]

    def check(self, new_q: str):
        cleaned_new = clean_text_for_comparison(new_q)
        matched_id = self.global_exact.get(cleaned_new)
        if matched_id is not None:
            return True, matched_id
        for q_id, cleaned_exist in self.file_norm:
            if difflib.SequenceMatcher(None, cleaned_new, cleaned_exist).ratio() >= self.similarity_threshold:
                return True, q_id
        return False, None

    def register(self, dy_ques_id: str, new_q: str):
        cleaned = clean_text_for_comparison(new_q)
        self.global_exact[cleaned] = dy_ques_id
        self.file_norm.append((dy_ques_id, cleaned))


LANGUAGE_NAMES = {"LN01": "Tamil", "LN02": "English"}
DOUBLE_PULLI_RE = re.compile(r'\u0BCD\u0BCD')
STRAY_TAMIL_MARK_RE = re.compile(r'(?:^|[\s(\[])[\u0BBE-\u0BCD\u0BD7]')
REPLACEMENT_CHAR_RE = re.compile(r'\ufffd')


def has_tamil_corruption(text: str) -> bool:
    return bool(REPLACEMENT_CHAR_RE.search(text) or DOUBLE_PULLI_RE.search(text) or STRAY_TAMIL_MARK_RE.search(text))


def normalize_tamil(text: str) -> str:
    return unicodedata.normalize('NFC', text.strip())


LONG_OPTION_EXEMPT_TYPES = {"Assertion and Reason", "Match the Following"}
MAX_OPTION_WORDS = 4


def option_is_too_long(option_text: str) -> bool:
    return len((option_text or "").split()) > MAX_OPTION_WORDS


MATCH_FOLLOWING_TYPE_NAME = "Match the Following"
LIST_I_RE = re.compile(r'\blist\s*i\b', re.IGNORECASE)
LIST_II_RE = re.compile(r'\blist\s*ii\b', re.IGNORECASE)


def is_valid_match_following(question_text: str) -> bool:
    """
    A 'Match the Following' question is only accepted if it visibly contains
    BOTH 'List I' and 'List II' headers. If either is missing, the question
    is rejected here and regenerated in a later wave instead of being shown
    to the user without its lists.
    """
    if not question_text:
        return False
    return bool(LIST_I_RE.search(question_text)) and bool(LIST_II_RE.search(question_text))


def is_language_pure(combined_text: str, ln_code: str) -> bool:
    tamil_chars = len(TAMIL_CHAR_RE.findall(combined_text))
    latin_chars = len(LATIN_CHAR_RE.findall(combined_text))
    total = tamil_chars + latin_chars
    if total == 0:
        return True
    if ln_code == "LN01":
        return latin_chars == 0 or (latin_chars / total) <= 0.12
    return tamil_chars == 0


NO_SOURCE_CITATION_INSTRUCTION = (
    "CRITICAL — NEVER cite or refer to the source material's location anywhere in dy_question, "
    "dy_ans_1..dy_ans_4, or dy_explain. Do not write things like 'as given on page 4', 'refer to "
    "lesson 3', 'as per the textbook', 'according to this chapter/unit/PDF/document/page/lesson', "
    "'as shown above/below', 'the text says', 'the book says', 'the passage says/states', 'it is "
    "written that', 'the material says/states', 'as mentioned in the text/book/passage', 'as "
    "explained in the text/book', or any similar reference to where the content came from or how "
    "it was worded in the source. Write the question and explanation as standalone, self-contained "
    "content, purely about the subject matter itself, with no mention of the book, page, lesson, "
    "chapter, unit, document, text, or passage at all -- not even indirectly. "
    "CRITICAL FOR dy_explain SPECIFICALLY: dy_explain must ONLY explain why the correct answer is "
    "correct, stated as a plain factual statement about the subject. Do not explain why the other "
    "three options are wrong, do not restate the question, and do not reference the source material "
    "in any way -- just the standalone factual reason the correct option is right."
)

SOURCE_CITATION_RE = re.compile(
    r'(\(?\s*(?:as\s+(?:given|shown|mentioned|stated|discussed)\s+(?:in|on|above|below)?\s*)?'
    r'(?:refer(?:red)?\s+to\s+)?(?:page|pg\.?|lesson|chapter|unit|section|ch\.?)\s*[:\-]?\s*\d+\s*\)?'
    r'|as\s+per\s+(?:the\s+)?(?:text\s?book|book|pdf|document|page|lesson|chapter|unit|material|text|passage)'
    r'|according\s+to\s+(?:the\s+)?(?:text\s?book|book|pdf|document|page|lesson|chapter|unit|material|text|passage)'
    r'|as\s+(?:given|shown|discussed|mentioned|stated|explained)\s+in\s+(?:the\s+)?(?:text\s?book|book|pdf|document|material|text|passage)'
    r'|(?:the\s+)?(?:text|book|passage|material|document|pdf)\s+(?:says|states|mentions|explains|tells\s+us)'
    r'|it\s+is\s+(?:written|stated|mentioned)\s+(?:in|that)'
    r'|(?:in|from)\s+(?:the\s+)?(?:text\s?book|book|pdf|document|text|passage)(?:\s*,)?'
    r'|as\s+(?:we\s+)?(?:can\s+)?(?:read|see)\s+in\s+(?:the\s+)?(?:text\s?book|book|pdf|document|text|passage))',
    re.IGNORECASE
)


def sanitize_generated_text(text: Optional[str]) -> Optional[str]:
    if not text:
        return text
    cleaned = SOURCE_CITATION_RE.sub('', text)
    cleaned = re.sub(r'[ \t]{2,}', ' ', cleaned)
    cleaned = re.sub(r'\s+([.,;:])', r'\1', cleaned)
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
    cleaned = re.sub(r'^[\s,;:\-]+', '', cleaned)
    cleaned = cleaned[0].upper() + cleaned[1:] if cleaned else cleaned
    return cleaned.strip()


CONCISE_LENGTH_INSTRUCTION = (
    " CRITICAL LENGTH RULE -- KEEP EVERYTHING SHORT: "
    "dy_question must be a short, simple, single sentence (roughly 8-18 words) -- never a long "
    "descriptive paragraph or a sentence copied wholesale from the textbook. Get straight to the "
    "point. "
    "dy_ans_1, dy_ans_2, dy_ans_3, and dy_ans_4 must EACH be extremely short: a single word, or at "
    "most a very short 2-3 word phrase (e.g. a name, a term, a number, a short label). NEVER write a "
    "full sentence, a clause, or a long descriptive phrase as an option -- if the true answer is a "
    "longer idea, reduce every option down to just the key word or term that distinguishes it, not a "
    "restatement of the whole idea. "
    "The one exception is the 'Match the Following' format: its List I / List II items must still be "
    "short single terms (a few words each), and its 4 options must still be short combination codes "
    "like 'A-1, B-2, C-3, D-4' -- not a restated sentence. For 'Assertion and Reason' questions, the 4 "
    "options are always the 4 fixed short combination statements described below, not paraphrased. "
    "Every explanation in dy_explain should also stay brief and to the point -- 1-2 short sentences, "
    "not a long write-up."
)

TAMIL_ACCURACY_INSTRUCTION = (
    " CRITICAL TAMIL ACCURACY: Read the Tamil words directly off the PDF page image, letter "
    "by letter, rather than recalling them from memory. Reproduce every word exactly as "
    "printed, including every pulli (்) mark and vowel sign -- a single wrong letter turns a "
    "Tamil word into a completely different word with a different meaning. Do not confuse "
    "visually similar letters (ல/ள/ழ, ந/ண/ன, ர/ற). Never duplicate a pulli mark, never leave "
    "a vowel sign floating without its consonant, and never output a replacement or unknown "
    "character; if a printed word is genuinely unclear, choose the closest correct Tamil word "
    "rather than emitting a broken one. Proofread every question, option, and explanation for "
    "spelling before finalizing your answer."
)

QUESTION_TYPES = [
    {"name": "Choose the Correct Answer (MCQ)", "instruction": "Write a straightforward multiple-choice question with one clearly correct answer among the 4 options."},
    {"name": "Fill in the Blanks", "instruction": "Write dy_question as a sentence from the material with a blank shown as '_____' that needs to be filled in; the 4 options are candidate words/phrases to fill the blank."},
    {"name": "Match the Following", "instruction": "Write dy_question as a 'Match the following' question. It MUST contain BOTH lists, laid out on their own lines, in EXACTLY this shape (use real line breaks, not a paragraph):\nMatch the following:\nList I\n(A) <item>\n(B) <item>\n(C) <item>\n(D) <item>\nList II\n(1) <item>\n(2) <item>\n(3) <item>\n(4) <item>\nEach List I / List II item must be a short, concise term readable within a few seconds. Then each of dy_ans_1..dy_ans_4 must present one complete candidate matching combination written as 'A-1, B-2, C-3, D-4' style (all four letters mapped), with only one option fully correct and the other three each wrong in at least one pairing."},
    {"name": "Complete the Sentence", "instruction": "Write dy_question as an incomplete sentence taken from the material; the 4 options are different ways to complete it, with only one being grammatically and factually correct."},
    {"name": "Identify the Correct Statement", "instruction": "Write dy_question asking the reader to identify which one of 4 given statements is correct; each option (dy_ans_1..dy_ans_4) must itself be a full standalone statement."},
    {"name": "Name the Following", "instruction": "Write dy_question describing a concept, process, place, or thing from the material and asking to name it; the 4 options are candidate names/terms."},
    {"name": "Which of the following", "instruction": "Write dy_question centered on the phrase 'Which of the following...' with 4 candidate answers."},
    {"name": "Assertion and Reason", "instruction": "Write dy_question presenting an Assertion (A) and a Reason (R) as two labeled statements drawn from the material. The 4 options must be the standard assertion-reason combinations: (1) both A and R are true and R correctly explains A, (2) both A and R are true but R does not explain A, (3) A is true but R is false, (4) A is false but R is true."},
    {"name": "Pick The Odd One Out", "instruction": "Write dy_question asking which of the 4 options does not belong with the other three, where the 4 options are related items from the material and one is the odd one out."},
    {"name": "Correct the Incorrect Statement", "instruction": "Write dy_question presenting a statement from the material that contains a factual error, asking the reader to select the correctly corrected version among the 4 options."},
    {"name": "Where", "instruction": "Write dy_question as a question beginning with 'Where' asking about a location."},
    {"name": "Who", "instruction": "Write dy_question as a question beginning with 'Who' asking about a person or entity."},
    {"name": "What", "instruction": "Write dy_question as a question beginning with 'What' asking to identify something."},
    {"name": "Which", "instruction": "Write dy_question as a question beginning with 'Which' asking to select among alternatives."},
]


def distribute_counts(total: int, buckets: int) -> List[int]:
    if buckets <= 0 or total <= 0:
        return [0] * max(buckets, 0)
    base, rem = divmod(total, buckets)
    return [base + (1 if i < rem else 0) for i in range(buckets)]


RETRY_DELAY_RE = re.compile(r"'retryDelay':\s*'(\d+(?:\.\d+)?)s'")
QUOTA_ERROR_MARKERS = ("RESOURCE_EXHAUSTED", "429")

DAILY_QUOTA_MARKERS = (
    "perday", "generaterequestsperdayperprojectpermodel",
    "prepayment credit", "prepayment credits depleted",
)


def _parse_retry_delay_seconds(error_msg, default: float = 5.0) -> float:
    m = RETRY_DELAY_RE.search(str(error_msg))
    return float(m.group(1)) if m else default


def _is_quota_error(error_msg) -> bool:
    s = str(error_msg)
    return any(marker in s for marker in QUOTA_ERROR_MARKERS)


def _is_daily_quota_error(error_msg) -> bool:
    s = str(error_msg).lower()
    return any(marker in s for marker in DAILY_QUOTA_MARKERS)


_KEY_COOLDOWN_UNTIL: dict = {}


def _key_is_cooling_down(key: str) -> bool:
    until = _KEY_COOLDOWN_UNTIL.get(key)
    return bool(until and time.time() < until)


def _put_key_on_cooldown(key: str, seconds: int, label: str = "") -> None:
    _KEY_COOLDOWN_UNTIL[key] = time.time() + seconds
    print(f"[quota] {label or 'key'} put on cooldown for {seconds}s (daily quota/billing exhausted).")


async def _get_cached_pdf_file(client, key: str, pdf_bytes: bytes, cache: dict):
    cached = cache.get(key)
    if cached is not None:
        return cached
    try:
        uploaded = await asyncio.to_thread(
            client.files.upload, file=BytesIO(pdf_bytes),
            config=types.UploadFileConfig(mime_type="application/pdf"),
        )
        for _ in range(15):
            state_name = getattr(getattr(uploaded, "state", None), "name", None)
            if state_name in (None, "ACTIVE"):
                break
            if state_name == "FAILED":
                raise RuntimeError("Gemini file upload reported FAILED state")
            await asyncio.sleep(1)
            uploaded = await asyncio.to_thread(client.files.get, name=uploaded.name)
        cache[key] = uploaded
        return uploaded
    except Exception as e:
        print(f"[pdf-cache] Upload via Files API failed for {key}, falling back to inline bytes: {e}")
        cache[key] = None
        return None


async def _async_call_gemini_chunk(
    key_pool, pdf_chunk_bytes, needed_count, avoid_questions, language_name,
    category_instruction="", max_retries_per_key=GEMINI_MAX_RETRIES_PER_KEY, pdf_file_cache=None,
):
    avoid_clause = ""
    if avoid_questions:
        joined = "\n".join(f"- {q}" for q in avoid_questions[-100:])
        avoid_clause = f"\n\nDO NOT generate any questions that rephrase or match these existing questions:\n{joined}"

    format_clause = (
        f" QUESTION FORMAT REQUIRED FOR THIS BATCH: {category_instruction} Regardless of the format, "
        f"dy_question must contain the full question text needed to answer it (including any statement, "
        f"blank sentence, assertion/reason pair, or list items), dy_ans_1..dy_ans_4 must contain the 4 "
        f"answer options, and dy_correct_ans must indicate which option is correct."
        if category_instruction else ""
    )

    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=QuestionList,
        thinking_config=types.ThinkingConfig(thinking_budget=GEMINI_THINKING_BUDGET),
        system_instruction=(
            f"Extract EXACTLY {needed_count} UNIQUE multiple-choice questions from this PDF page range. "
            f"Each must have 4 distinct options and a clear explanation in 'dy_explain'."
            f"{format_clause} {NO_SOURCE_CITATION_INSTRUCTION} {CONCISE_LENGTH_INSTRUCTION} "
            f"Write the question, all 4 options, and the explanation ENTIRELY in {language_name} script. "
            f"Do not switch languages partway through, and do not add parenthetical translations or "
            f"English glosses inside Tamil text (or vice versa). Technical terms that have no natural "
            f"translation may keep their standard short form (e.g. RAM, GDP), but do not add explanatory "
            f"English phrases next to Tamil words." + (TAMIL_ACCURACY_INSTRUCTION if language_name == "Tamil" else "")
        )
    )
    prompt_text = f"Generate {needed_count} unique questions in {language_name}.{avoid_clause}"
    last_err = None
    any_key_usable = False

    for label, key, client in key_pool:
        if _key_is_cooling_down(key):
            print(f"[quota] skipping {label} (on cooldown from an earlier daily-quota/billing hit)")
            continue
        any_key_usable = True

        pdf_part = None
        if pdf_file_cache is not None:
            cached_file = await _get_cached_pdf_file(client, key, pdf_chunk_bytes, pdf_file_cache)
            if cached_file is not None:
                pdf_part = cached_file
        if pdf_part is None:
            pdf_part = types.Part.from_bytes(data=pdf_chunk_bytes, mime_type="application/pdf")

        contents = [pdf_part, prompt_text]

        for attempt in range(max_retries_per_key + 1):
            try:
                response = await client.aio.models.generate_content(
                    model='gemini-2.5-flash', contents=contents, config=config,
                )
                if response.parsed:
                    return response.parsed
                if response.text:
                    return QuestionList.model_validate_json(response.text)
                return QuestionList(questions=[])
            except Exception as e:
                err_str = str(e)
                last_err = err_str
                if _is_quota_error(err_str):
                    if _is_daily_quota_error(err_str):
                        _put_key_on_cooldown(key, GEMINI_DAILY_COOLDOWN_SECONDS, label=label)
                        break
                    if attempt < max_retries_per_key:
                        delay = min(_parse_retry_delay_seconds(err_str, default=3.0), 10.0)
                        print(f"[quota] {label} hit a rate limit, retrying in {delay:.1f}s "
                              f"(attempt {attempt + 1}/{max_retries_per_key})")
                        await asyncio.sleep(delay + 0.3)
                        continue
                    print(f"[quota] {label} exhausted its retries for this chunk, trying next key if available...")
                    break
                print(f"Error processing chunk via Gemini SDK ({label}): {err_str[:400]}")
                return QuestionList(questions=[])

    if not any_key_usable:
        print("[quota] Every configured key is currently on cooldown (all daily quotas/billing exhausted). "
              "Add another key, wait for the cooldown/UTC quota reset, or enable billing on a key.")
    else:
        print(f"[quota] All usable API key(s) exhausted for this chunk. Last error: {str(last_err)[:300]}")
    return QuestionList(questions=[])


def extract_pages_from_pdf_bytes(pdf_bytes: bytes) -> List[str]:
    reader = PdfReader(BytesIO(pdf_bytes))
    pages_text = []
    for page in reader.pages:
        text = page.extract_text()
        if text and text.strip():
            pages_text.append(text.strip())
    return pages_text


SUBJECT_PREFIX_OVERRIDES = {"COMPUTER SCIENCE": "CS", "COMPUTER APPLICATION": "CA"}


def get_subject_prefix(subject: str) -> str:
    sub_upper = subject.upper().strip()
    if sub_upper in SUBJECT_PREFIX_OVERRIDES:
        return SUBJECT_PREFIX_OVERRIDES[sub_upper]
    if sub_upper in ["BIOLOGY", "BOTANY", "ZOOLOGY"]:
        return "bio"
    clean_sub = re.sub(r'[^A-Z]', '', sub_upper)
    if len(clean_sub) >= 2:
        return clean_sub[:2].lower()
    if len(clean_sub) > 0:
        return clean_sub.lower()
    return "gen"


def _load_gemini_key_pool() -> List[tuple]:
    ordered_keys = []
    labels = {}
    paid_key = os.getenv("GEMINI_API_KEY_PAID", "").strip()
    if paid_key:
        ordered_keys.append(paid_key)
        labels[paid_key] = "paid key"
    raw_multi = os.getenv("GEMINI_API_KEYS", "")
    free_idx = 1
    for k in raw_multi.split(","):
        k = k.strip()
        if k and k not in ordered_keys:
            ordered_keys.append(k)
            labels[k] = f"free key #{free_idx}"
            free_idx += 1
    single = os.getenv("GEMINI_API_KEY", "").strip()
    if single and single not in ordered_keys:
        ordered_keys.append(single)
        labels[single] = "key (GEMINI_API_KEY)"
    return [(labels[k], k, genai.Client(api_key=k)) for k in ordered_keys]


DY_CODE_RE = re.compile(r'^AI[A-Z0-9]{2,28}$')


def validate_and_clean_dy_code(dy_code: Optional[str]) -> str:
    cleaned = (dy_code or "").strip().upper()
    if not cleaned:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
            detail="dy_code (Exam Code) is required. Select a week option or enter a custom code in the UI.")
    if not DY_CODE_RE.match(cleaned):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid dy_code: it must start with 'AI' and contain only uppercase letters/digits (e.g. AITSB7S01).")
    return cleaned


DY_QUES_PREFIX_RE = re.compile(r'^[A-Z0-9]{2,20}$')


def validate_and_clean_dy_ques_prefix(dy_ques_prefix: Optional[str]) -> Optional[str]:
    cleaned = (dy_ques_prefix or "").strip().upper()
    if not cleaned:
        return None
    if not DY_QUES_PREFIX_RE.match(cleaned):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid DY Question ID prefix: use only uppercase letters/digits, 2-20 characters (e.g. AI8MA2).")
    return cleaned

GENERATION_JOBS_MAX_AGE_SECONDS = 60 * 60 * 2


def db_create_job(job_id: str, total: int) -> None:
    progress = json.dumps({"stage": "Queued", "generated": 0, "total": total, "wave": 0})
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO generation_jobs (job_id, status, progress, result, error, error_status_code, created_at) "
            "VALUES (?, 'running', ?, NULL, NULL, NULL, ?)",
            (job_id, progress, time.time())
        )
        conn.commit()


def db_update_job_progress(job_id: str, **kwargs) -> None:
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT progress FROM generation_jobs WHERE job_id = ?", (job_id,))
        row = cursor.fetchone()
        if not row:
            return
        progress = json.loads(row[0]) if row[0] else {}
        progress.update(kwargs)
        cursor.execute("UPDATE generation_jobs SET progress = ? WHERE job_id = ?", (json.dumps(progress), job_id))
        conn.commit()


def db_set_job_done(job_id: str, result: dict) -> None:
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE generation_jobs SET status = 'done', result = ? WHERE job_id = ?",
            (json.dumps(result, ensure_ascii=False), job_id)
        )
        conn.commit()


def db_set_job_error(job_id: str, error: str, status_code: int = 500) -> None:
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE generation_jobs SET status = 'error', error = ?, error_status_code = ? WHERE job_id = ?",
            (error, status_code, job_id)
        )
        conn.commit()


def db_get_job(job_id: str) -> Optional[dict]:
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT status, progress, result, error, error_status_code, created_at "
            "FROM generation_jobs WHERE job_id = ?",
            (job_id,)
        )
        row = cursor.fetchone()
        if not row:
            return None
        status_val, progress, result, error, error_status_code, created_at = row
        return {
            "status": status_val,
            "progress": json.loads(progress) if progress else {},
            "result": json.loads(result) if result else None,
            "error": error,
            "error_status_code": error_status_code or 500,
            "created_at": created_at,
        }


def db_delete_job(job_id: str) -> None:
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM generation_jobs WHERE job_id = ?", (job_id,))
        conn.commit()


def db_prune_old_jobs() -> None:
    cutoff = time.time() - GENERATION_JOBS_MAX_AGE_SECONDS
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM generation_jobs WHERE created_at < ?", (cutoff,))
        conn.commit()


async def _run_generation_job(job_id, pdf_bytes, board, standard, subject, num_questions, difficulty, dy_code, dy_ques_prefix):
    def set_progress(**kwargs):

        asyncio.create_task(asyncio.to_thread(db_update_job_progress, job_id, **kwargs))

    try:
        key_pool = _load_gemini_key_pool()
        if not key_pool:
            raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="No Gemini API key configured. Set GEMINI_API_KEY_PAID and/or GEMINI_API_KEYS "
                       "(comma-separated) -- or the legacy single GEMINI_API_KEY -- in your terminal "
                       "before starting the server, e.g. $env:GEMINI_API_KEY_PAID=\"...\"")
        if all(_key_is_cooling_down(k) for _, k, _ in key_pool):
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="All configured Gemini API keys are currently on cooldown from earlier daily-quota/"
                       "billing exhaustion. Add another key, wait for the quota to reset, or enable billing "
                       "on one key.")

        dy_code_clean = validate_and_clean_dy_code(dy_code)
        custom_dy_ques_prefix = validate_and_clean_dy_ques_prefix(dy_ques_prefix)
        clean_difficulty = (difficulty or "EASY").strip().upper()
        if clean_difficulty not in ("EASY", "MODERATE", "HARD"):
            clean_difficulty = "EASY"

        set_progress(stage="Reading PDF")
        pages_text = await asyncio.to_thread(extract_pages_from_pdf_bytes, pdf_bytes)
        total_pages = len(pages_text)
        if total_pages == 0:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not extract readable text from the provided PDF file.")

        ln_code = detect_language("\n".join(pages_text))

        existing_group = await asyncio.to_thread(find_existing_group_by_code, dy_code_clean)
        if existing_group:
            file_key, clean_board, clean_standard, clean_subject = existing_group
        else:
            clean_subject = subject.upper().strip()
            clean_standard = standard.strip()
            clean_board = board.upper().strip()
            file_key = dy_code_clean

        language_name = LANGUAGE_NAMES.get(ln_code, "English")

        def get_db_context():
            with get_db() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT dy_ques_id, dy_question FROM quiz_questions")
                global_pairs = [(row[0], row[1].strip()) for row in cursor.fetchall()]
                cursor.execute("SELECT dy_ques_id, dy_question FROM quiz_questions WHERE file_key = ?", (file_key,))
                file_pairs = [(row[0], row[1].strip()) for row in cursor.fetchall()]

                if custom_dy_ques_prefix:
                    id_prefix = custom_dy_ques_prefix
                    cursor.execute("SELECT dy_ques_id FROM quiz_questions WHERE dy_ques_id LIKE ?", (f"{custom_dy_ques_prefix}%",))
                    rows = cursor.fetchall()
                    max_num = 0
                    for (q_id,) in rows:
                        q_id_str = str(q_id)
                        if q_id_str.startswith(custom_dy_ques_prefix):
                            suffix = q_id_str[len(custom_dy_ques_prefix):]
                            if suffix.isdigit():
                                max_num = max(max_num, int(suffix))
                else:
                    id_prefix = get_subject_prefix(clean_subject)
                    cursor.execute(
                        "SELECT dy_ques_id FROM quiz_questions WHERE dy_ques_id LIKE ? AND standard = ? AND subject = ? AND board = ?",
                        (f"%{id_prefix}%", clean_standard, clean_subject, clean_board)
                    )
                    rows = cursor.fetchall()
                    max_num = 0
                    for (q_id,) in rows:
                        match = re.search(rf'{id_prefix}(\d+)', str(q_id), re.IGNORECASE)
                        if match:
                            max_num = max(max_num, int(match.group(1)))

                cursor.execute("SELECT DISTINCT ln_code FROM quiz_questions WHERE file_key = ?", (file_key,))
                existing_ln_codes = [r[0] for r in cursor.fetchall()]
                return global_pairs, file_pairs, id_prefix, max_num, existing_ln_codes

        global_pairs, file_pairs, prefix, max_num, existing_ln_codes = await asyncio.to_thread(get_db_context)

        if existing_ln_codes and ln_code not in existing_ln_codes:
            existing_lang_name = LANGUAGE_NAMES.get(existing_ln_codes[0], existing_ln_codes[0])
            raise HTTPException(status_code=status.HTTP_409_CONFLICT,
                detail=(f"'{file_key}' already contains {existing_lang_name} questions, but this PDF was "
                        f"detected as {language_name}. Mixing languages within the same dy_code group is "
                        f"not allowed. Upload a {existing_lang_name}-medium PDF for this dy_code, or use a "
                        f"different dy_code so it doesn't merge with the existing set."))

        dedup = DedupState(global_pairs, file_pairs)
        file_pair_ids = {q_id for q_id, _ in file_pairs}
        other_texts = [text for q_id, text in global_pairs if q_id not in file_pair_ids]
        avoid_texts = [text for _, text in file_pairs] + other_texts[-80:]

        current_seq = max_num
        created_at = datetime.now().isoformat()
        DB_DY_PATTERN, DB_DY_SECONDS = 1, 18

        records_to_insert = []
        added_questions: List[dict] = []
        duplicate_hits: List[dict] = []
        language_rejects: List[dict] = []
        length_rejects: List[dict] = []
        match_following_rejects: List[dict] = []
        type_breakdown = {qt["name"]: 0 for qt in QUESTION_TYPES}

        category_targets = distribute_counts(num_questions, len(QUESTION_TYPES))
        target_by_name = {qt["name"]: t for qt, t in zip(QUESTION_TYPES, category_targets)}
        name_to_category = {qt["name"]: qt for qt in QUESTION_TYPES}
        type_order = [qt["name"] for qt in QUESTION_TYPES]

        semaphore = asyncio.Semaphore(GEMINI_CONCURRENCY)
        pdf_file_cache: dict = {}

        set_progress(stage="Generating questions", total=num_questions, generated=0, wave=0)

        async def fetch_category(category, remaining):
            over_ask = remaining + max(2, math.ceil(remaining * 0.4))
            async with semaphore:
                result = await _async_call_gemini_chunk(
                    key_pool, pdf_bytes, over_ask, avoid_texts, language_name, category["instruction"],
                    pdf_file_cache=pdf_file_cache,
                )
            return category, result

        def all_keys_exhausted() -> bool:
            return all(_key_is_cooling_down(k) for _, k, _ in key_pool)

        MAX_WAVES = int(os.getenv("GENERATION_MAX_WAVES", "30"))
        wave_num = 0
        redistribute_cursor = 0
        quota_stopped_early = False

        while len(added_questions) < num_questions and wave_num < MAX_WAVES:
            if all_keys_exhausted():
                quota_stopped_early = True
                break

            pending_names = [n for n in type_order if type_breakdown[n] < target_by_name[n]]
            if not pending_names:
                deficit = num_questions - len(added_questions)
                if deficit <= 0:
                    break
                for _ in range(deficit):
                    name = type_order[redistribute_cursor % len(type_order)]
                    target_by_name[name] += 1
                    redistribute_cursor += 1
                pending_names = [n for n in type_order if type_breakdown[n] < target_by_name[n]]
                if not pending_names:
                    break

            wave_num += 1
            set_progress(wave=wave_num, stage=f"Generating questions (wave {wave_num})")
            wave_results = await asyncio.gather(*[
                fetch_category(name_to_category[name], target_by_name[name] - type_breakdown[name])
                for name in pending_names
            ])

            for category, result in wave_results:
                target = target_by_name[category["name"]]
                for q in result.questions:
                    if type_breakdown[category["name"]] >= target or len(added_questions) >= num_questions:
                        break

                    q_text = sanitize_generated_text(normalize_tamil(q.dy_question))
                    q.dy_ans_1 = sanitize_generated_text(normalize_tamil(q.dy_ans_1))
                    q.dy_ans_2 = sanitize_generated_text(normalize_tamil(q.dy_ans_2))
                    q.dy_ans_3 = sanitize_generated_text(normalize_tamil(q.dy_ans_3))
                    q.dy_ans_4 = sanitize_generated_text(normalize_tamil(q.dy_ans_4))
                    q.dy_explain = sanitize_generated_text(normalize_tamil(q.dy_explain))
                    if not q_text:
                        continue

                    combined_text = " ".join([q_text, q.dy_ans_1, q.dy_ans_2, q.dy_ans_3, q.dy_ans_4, q.dy_explain])
                    if not is_language_pure(combined_text, ln_code):
                        language_rejects.append({"attempted_question": q_text})
                        avoid_texts.append(q_text)
                        continue

                    if ln_code == "LN01" and has_tamil_corruption(combined_text):
                        language_rejects.append({"attempted_question": q_text, "reason": "script_corruption"})
                        avoid_texts.append(q_text)
                        continue

                    if category["name"] not in LONG_OPTION_EXEMPT_TYPES and any(
                        option_is_too_long(opt) for opt in (q.dy_ans_1, q.dy_ans_2, q.dy_ans_3, q.dy_ans_4)
                    ):
                        length_rejects.append({"attempted_question": q_text})
                        avoid_texts.append(q_text)
                        continue

                    if category["name"] == MATCH_FOLLOWING_TYPE_NAME and not is_valid_match_following(q_text):
                        match_following_rejects.append({"attempted_question": q_text})
                        avoid_texts.append(q_text)
                        continue

                    is_dup, matched_id = dedup.check(q_text)
                    if is_dup:
                        duplicate_hits.append({"attempted_question": q_text, "matched_dy_ques_id": matched_id})
                        avoid_texts.append(q_text)
                        continue

                    current_seq += 1
                    dy_ques_id = (f"{custom_dy_ques_prefix}{current_seq:02d}" if custom_dy_ques_prefix
                                  else f"AI{clean_standard}{prefix.upper()}{current_seq:03d}")
                    dy_order = str(current_seq)
                    normalized_ans = normalize_correct_answer(q.dy_correct_ans, q.dy_ans_1, q.dy_ans_2, q.dy_ans_3, q.dy_ans_4)

                    records_to_insert.append((
                        dy_ques_id, dy_code_clean, ln_code, dy_order, DB_DY_PATTERN, DB_DY_SECONDS,
                        q_text, "", normalize_tamil(q.dy_ans_1), normalize_tamil(q.dy_ans_2),
                        normalize_tamil(q.dy_ans_3), normalize_tamil(q.dy_ans_4), normalized_ans,
                        normalize_tamil(q.dy_explain), "", created_at, None, clean_subject, clean_standard,
                        clean_board, file_key, clean_difficulty, custom_dy_ques_prefix or ""
                    ))
                    dedup.register(dy_ques_id, q_text)
                    avoid_texts.append(q_text)
                    added_questions.append({"dy_ques_id": dy_ques_id, "dy_question": q_text, "question_type": category["name"]})
                    type_breakdown[category["name"]] += 1

            set_progress(generated=len(added_questions))

        set_progress(stage="Saving to database")

        def save_generated_questions():
            with get_db() as conn:
                cursor = conn.cursor()
                if records_to_insert:
                    cursor.executemany(
                        """
                        INSERT INTO quiz_questions (
                            dy_ques_id, dy_code, ln_code, dy_order, dy_pattern, dy_seconds,
                            dy_question, dy_image_name, dy_ans_1, dy_ans_2, dy_ans_3, dy_ans_4,
                            dy_correct_ans, dy_explain, dy_explain_image_name, created_at,
                            updated_at, subject, standard, board, file_key, difficulty, dy_ques_prefix
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        records_to_insert
                    )
                    conn.commit()
                cursor.execute(BASE_SELECT_QUERY + FILTER_FILE_KEY + ORDER_BY_SEQUENCE, (file_key,))
                return cursor.fetchall()

        all_file_rows = await asyncio.to_thread(save_generated_questions)

        new_ids = {a["dy_ques_id"] for a in added_questions}
        dup_attempts_by_id: dict = {}
        for d in duplicate_hits:
            matched = d["matched_dy_ques_id"]
            if matched:
                dup_attempts_by_id[matched] = dup_attempts_by_id.get(matched, 0) + 1

        all_file_questions = []
        for r in all_file_rows:
            item = row_to_compact_dict(r)
            item["is_new"] = item["dy_ques_id"] in new_ids
            item["duplicate_attempts"] = dup_attempts_by_id.get(item["dy_ques_id"], 0)
            all_file_questions.append(item)

        quota_limited = (num_questions - len(added_questions)) > 0
        message = None
        if quota_limited:
            if quota_stopped_early:
                cooling = [label for label, k, _ in key_pool if _key_is_cooling_down(k)]
                message = (f"Only {len(added_questions)} of {num_questions} requested questions were generated "
                           f"because every configured Gemini key hit its daily quota/billing limit mid-batch: "
                           f"{', '.join(cooling)}. Add another key in GEMINI_API_KEYS/.env, wait for the daily "
                           f"quota to reset, or enable billing on a key, then generate again with the same Exam "
                           f"Code to append the rest.")
            else:
                message = (f"Only {len(added_questions)} of {num_questions} requested questions were generated after "
                           f"{wave_num} generation rounds. This usually means the source PDF doesn't contain enough "
                           f"distinct, extractable content to produce that many unique questions without repeating "
                           f"itself. Try requesting fewer questions for this PDF, or generate again with the same "
                           f"Exam Code later to append more once you have additional source material.")

        result = {
            "status": "success", "heading": f"(File Group: {file_key})", "file_key": file_key,
            "appended_to_existing_file": bool(existing_group), "dy_code": dy_code_clean,
            "dy_ques_prefix": custom_dy_ques_prefix, "difficulty": clean_difficulty,
            "generated_at": created_at, "language": language_name, "total_pdf_pages": total_pages,
            "count": len(all_file_questions), "newly_added_count": len(added_questions),
            "duplicate_skipped_count": len(duplicate_hits), "language_rejected_count": len(language_rejects),
            "length_rejected_count": len(length_rejects),
            "match_following_rejected_count": len(match_following_rejects),
            "type_breakdown": type_breakdown,
            "quota_limited": quota_limited, "message": message, "questions": all_file_questions
        }


        await asyncio.to_thread(db_set_job_done, job_id, result)
        set_progress(stage="Done", generated=len(added_questions))

    except HTTPException as e:
        await asyncio.to_thread(
            db_set_job_error, job_id,
            e.detail if isinstance(e.detail, str) else str(e.detail), e.status_code
        )
    except Exception as e:
        await asyncio.to_thread(db_set_job_error, job_id, f"An unexpected error occurred: {str(e)}", 500)


@app.post("/generate-questions/start")
async def generate_questions_start(
    file: Annotated[UploadFile, File()],
    board: Annotated[str, Form()] = "CBSE",
    standard: Annotated[str, Form()] = "10",
    subject: Annotated[str, Form()] = "GENERAL",
    num_questions: Annotated[int, Form()] = 10,
    difficulty: Annotated[str, Form()] = "EASY",
    dy_code: Annotated[Optional[str], Form()] = None,
    dy_ques_prefix: Annotated[Optional[str], Form()] = None,
):
    await asyncio.to_thread(db_prune_old_jobs)
    pdf_bytes = await file.read()
    job_id = f"job_{int(time.time()*1000)}_{os.urandom(4).hex()}"
    await asyncio.to_thread(db_create_job, job_id, num_questions)
    asyncio.create_task(_run_generation_job(
        job_id, pdf_bytes, board, standard, subject, num_questions, difficulty, dy_code, dy_ques_prefix
    ))
    return {"status": "success", "job_id": job_id}


@app.get("/generate-questions/status")
async def generate_questions_status(job_id: Annotated[str, Query()]):
    job = await asyncio.to_thread(db_get_job, job_id)
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Unknown or expired job_id. If this happened right after starting a generation, the "
                   "server may have restarted mid-job (common on Render's free tier when the instance "
                   "spins down from inactivity) -- please start the generation again."
        )
    response_body = {"status": job["status"], "progress": job["progress"]}
    if job["status"] == "done":
        response_body["result"] = job["result"]
    elif job["status"] == "error":
        response_body["detail"] = job["error"]
    return response_body


@app.post("/generate-questions")
async def generate_questions(
    file: Annotated[UploadFile, File()],
    board: Annotated[str, Form()] = "CBSE",
    standard: Annotated[str, Form()] = "10",
    subject: Annotated[str, Form()] = "GENERAL",
    num_questions: Annotated[int, Form()] = 10,
    difficulty: Annotated[str, Form()] = "EASY",
    dy_code: Annotated[Optional[str], Form()] = None,
    dy_ques_prefix: Annotated[Optional[str], Form()] = None,
):
    pdf_bytes = await file.read()
    job_id = f"sync_{int(time.time()*1000)}_{os.urandom(4).hex()}"
    await asyncio.to_thread(db_create_job, job_id, num_questions)
    await _run_generation_job(job_id, pdf_bytes, board, standard, subject, num_questions, difficulty, dy_code, dy_ques_prefix)
    job = await asyncio.to_thread(db_get_job, job_id)
    await asyncio.to_thread(db_delete_job, job_id)
    if not job:
        raise HTTPException(status_code=500, detail="Job vanished unexpectedly.")
    if job["status"] == "error":
        raise HTTPException(status_code=job.get("error_status_code", 500), detail=job["error"])
    return job["result"]


async def _push_rows_concurrently(rows_with_order, exam_type, exam_code):
    """
    rows_with_order: list of (live_order:int, row:tuple)
    Pushes every item, bounded by PUSH_CONCURRENCY at a time, and returns
    (pushed:list, failed:list). Every single row is attempted -- none are
    silently dropped due to concurrency limits.
    """
    semaphore = asyncio.Semaphore(PUSH_CONCURRENCY)
    pushed, failed = [], []

    async with httpx.AsyncClient() as client:
        async def push_one(live_order, row):
            dy_ques_id = row[1]
            async with semaphore:
                try:
                    live_payload = row_to_live_payload(row, exam_type, exam_code)
                    live_payload["qsOrder"] = live_order
                    ok, detail = await post_question_to_live_db(client, live_payload)
                except Exception as e:
                    ok, detail = False, f"Unexpected error building/sending payload: {e}"
                    live_payload = {"quesId": dy_ques_id}
            await asyncio.to_thread(log_push_result, dy_ques_id, exam_type, live_payload.get("quesId"), ok, detail)
            return {"dy_ques_id": dy_ques_id, "quesId": live_payload.get("quesId"), "response": detail,
                    "_live_order": live_order, "_ok": ok}

        results = await asyncio.gather(*[push_one(order, row) for order, row in rows_with_order])

    for item in results:
        (pushed if item.pop("_ok") else failed).append(item)
    return pushed, failed


async def _retry_failed_rows(failed, rows_by_id, exam_type, exam_code):
    """One more concurrent pass over everything that failed the first time."""
    if not failed:
        return [], []
    retry_targets = []
    for item in failed:
        row = rows_by_id.get(item["dy_ques_id"])
        if row is not None:
            retry_targets.append((item["_live_order"], row))
    if not retry_targets:
        return [], failed

    pushed, still_failed = await _push_rows_concurrently(retry_targets, exam_type, exam_code)
    return pushed, still_failed


@app.post("/push-to-live")
async def push_to_live(payload: PushToLiveRequest):
    if not LIVE_DB_API_URL or not LIVE_DB_API_TOKEN:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="LIVE_DB_API_URL / LIVE_DB_API_TOKEN are not configured on the server (.env).")
    if not payload.file_key and not payload.dy_ques_ids:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either file_key (push a whole batch) or dy_ques_ids (push a specific selection).")

    def load_rows():
        if payload.dy_ques_ids:
            return fetch_rows_by_dy_ques_ids(payload.dy_ques_ids)

        return fetch_filtered_rows(payload.file_key, None, None, None)

    rows = await asyncio.to_thread(load_rows)
    if not rows:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No matching questions found.")

    all_ids = [r[1] for r in rows]
    already_pushed = set()
    if not payload.force:
        already_pushed = await asyncio.to_thread(get_already_pushed, all_ids, payload.exam_type)

    rows_to_push = [r for r in rows if r[1] not in already_pushed]
    rows_by_id = {r[1]: r for r in rows_to_push}
    rows_with_order = list(enumerate(rows_to_push, 1))
    total_to_attempt = len(rows_with_order)

    pushed, failed = await _push_rows_concurrently(rows_with_order, payload.exam_type, payload.exam_code)

    if failed:
        retried_pushed, still_failed = await _retry_failed_rows(failed, rows_by_id, payload.exam_type, payload.exam_code)
        pushed.extend(retried_pushed)
        failed = still_failed

    for item in pushed + failed:
        item.pop("_live_order", None)

    return {
        "status": "success", "exam_type": EXAM_TYPE_MAP[payload.exam_type], "total_selected": len(rows),
        "total_attempted": total_to_attempt, "skipped_already_pushed": len(already_pushed),
        "pushed_count": len(pushed), "failed_count": len(failed),
        "all_pushed": len(pushed) == total_to_attempt and len(failed) == 0,
        "pushed": pushed, "failed": failed,
    }


@app.post("/push-json-to-live")
async def push_json_to_live(
    file: Annotated[UploadFile, File()],
    exam_type: Annotated[Literal["daily", "schedule", "online"], Form()],
    exam_code: Annotated[Optional[str], Form()] = None,
    force: Annotated[bool, Form()] = False,
):
    if not LIVE_DB_API_URL or not LIVE_DB_API_TOKEN:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="LIVE_DB_API_URL / LIVE_DB_API_TOKEN are not configured on the server (.env).")

    raw = await file.read()
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Uploaded file is not valid JSON: {e}")

    questions = data.get("questions") if isinstance(data, dict) else data
    if not isinstance(questions, list) or not questions:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
            detail="JSON must contain a 'questions' array (or be a top-level array) with at least one question. "
                   "Each item needs dy_ques_id, dy_question, dy_ans_1..4 and dy_correct_ans.")

    required_fields = ("dy_ques_id", "dy_question", "dy_ans_1", "dy_ans_2", "dy_ans_3", "dy_ans_4", "dy_correct_ans")
    valid_items, invalid_items = [], []
    seen_ids = set()
    for idx, q in enumerate(questions):
        if not isinstance(q, dict):
            invalid_items.append({"index": idx, "reason": "not a JSON object"})
            continue
        missing = [f for f in required_fields if not str(q.get(f, "")).strip()]
        if missing:
            invalid_items.append({"index": idx, "dy_ques_id": q.get("dy_ques_id"), "reason": f"missing/empty fields: {', '.join(missing)}"})
            continue
        if q["dy_ques_id"] in seen_ids:
            invalid_items.append({"index": idx, "dy_ques_id": q.get("dy_ques_id"), "reason": "duplicate dy_ques_id within uploaded file"})
            continue
        seen_ids.add(q["dy_ques_id"])
        valid_items.append(q)

    if not valid_items:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No valid questions found in the uploaded JSON.")

    all_ids = [q["dy_ques_id"] for q in valid_items]
    already_pushed = set()
    if not force:
        already_pushed = await asyncio.to_thread(get_already_pushed, all_ids, exam_type)

    items_to_push = [q for q in valid_items if q["dy_ques_id"] not in already_pushed]
    total_to_attempt = len(items_to_push)

    semaphore = asyncio.Semaphore(PUSH_CONCURRENCY)
    pushed, failed = [], []

    async with httpx.AsyncClient() as client:
        async def push_one(live_order, q):
            dy_ques_id = q["dy_ques_id"]
            async with semaphore:
                try:
                    live_payload = dict_to_live_payload(q, exam_type, exam_code)
                    live_payload["qsOrder"] = live_order
                    ok, detail = await post_question_to_live_db(client, live_payload)
                except Exception as e:
                    ok, detail = False, f"Unexpected error building/sending payload: {e}"
                    live_payload = {"quesId": dy_ques_id}
            await asyncio.to_thread(log_push_result, dy_ques_id, exam_type, live_payload.get("quesId"), ok, detail)
            return {"dy_ques_id": dy_ques_id, "quesId": live_payload.get("quesId"), "response": detail, "_ok": ok}

        results = await asyncio.gather(*[push_one(order, q) for order, q in enumerate(items_to_push, 1)])

    for item in results:
        (pushed if item.pop("_ok") else failed).append(item)

    return {
        "status": "success", "exam_type": EXAM_TYPE_MAP[exam_type], "total_in_file": len(questions),
        "valid_count": len(valid_items), "invalid_skipped": invalid_items,
        "skipped_already_pushed": len(already_pushed), "total_attempted": total_to_attempt,
        "pushed_count": len(pushed), "failed_count": len(failed),
        "all_pushed": len(pushed) == total_to_attempt and len(failed) == 0,
        "pushed": pushed, "failed": failed,
    }


@app.get("/live-push-status")
async def live_push_status(
    exam_type: Annotated[Literal["daily", "schedule", "online"], Query()],
    file_key: Annotated[Optional[str], Query()] = None,
):
    def fetch():
        with get_db() as conn:
            cursor = conn.cursor()
            if file_key:
                cursor.execute(
                    """
                    SELECT l.dy_ques_id, l.status, l.live_ques_id, l.pushed_at
                    FROM live_push_log l JOIN quiz_questions q ON q.dy_ques_id = l.dy_ques_id
                    WHERE l.exam_type = ? AND q.file_key = ?
                    """, (exam_type, file_key)
                )
            else:
                cursor.execute("SELECT dy_ques_id, status, live_ques_id, pushed_at FROM live_push_log WHERE exam_type = ?", (exam_type,))
            return cursor.fetchall()

    rows = await asyncio.to_thread(fetch)
    return {
        "status": "success", "exam_type": EXAM_TYPE_MAP[exam_type],
        "records": [{"dy_ques_id": r[0], "status": r[1], "live_ques_id": r[2], "pushed_at": r[3]} for r in rows]
    }


@app.get("/files-history")
async def get_files_history():
    def fetch_history():
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT file_key, standard, subject, board, COUNT(*) as q_count,
                       MIN(created_at) as first_generated_at, MAX(created_at) as last_generated_at
                FROM quiz_questions WHERE file_key IS NOT NULL GROUP BY file_key
            """)
            return cursor.fetchall()

    try:
        rows = await asyncio.to_thread(fetch_history)
        files_list = [
            {"file_key": r[0], "standard": r[1], "subject": r[2], "board": r[3],
             "count": r[4], "generated_at": r[5], "last_updated_at": r[6]} for r in rows
        ]
        return {"status": "success", "files": files_list}
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.delete("/files")
async def delete_file_record(file_key: Annotated[str, Query()]):
    def delete_records():
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM quiz_questions WHERE file_key = ?", (file_key,))
            deleted_count = cursor.rowcount
            conn.commit()
            return deleted_count

    try:
        deleted_count = await asyncio.to_thread(delete_records)
        if deleted_count == 0:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"No records found for file_key: {file_key}")
        return {"status": "success", "message": f"Successfully deleted {deleted_count} questions for {file_key}"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.get("/questions")
async def get_all_questions(
    response: Response,
    file_key: Annotated[Optional[str], Query()] = None,
    search: Annotated[Optional[str], Query()] = None,
    standard: Annotated[Optional[str], Query()] = None,
    subject: Annotated[Optional[str], Query()] = None,
):
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    try:
        rows = await asyncio.to_thread(fetch_filtered_rows, file_key, search, standard, subject)
        questions = [row_to_compact_dict(r) for r in rows]
        heading_str = build_heading(rows[-1]) if rows else ""
        return {"status": "success", "heading": heading_str, "count": len(questions), "questions": questions}
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.get("/download/json")
async def download_json(
    file_key: Annotated[Optional[str], Query()] = None,
    search: Annotated[Optional[str], Query()] = None,
    standard: Annotated[Optional[str], Query()] = None,
    subject: Annotated[Optional[str], Query()] = None,
):
    try:
        rows = await asyncio.to_thread(fetch_filtered_rows, file_key, search, standard, subject)
        filename_base = build_filename_base(file_key, search)
        questions = [row_to_clean_download_dict(r) for r in rows]
        json_str = json.dumps({"questions": questions}, indent=4, ensure_ascii=False)
        stream = BytesIO(json_str.encode("utf-8"))
        return StreamingResponse(stream, media_type="application/json", headers={
            "Content-Disposition": f"attachment; filename={filename_base}.json",
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache", "Expires": "0",
        })
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@app.get("/download/text")
async def download_text(
    file_key: Annotated[Optional[str], Query()] = None,
    search: Annotated[Optional[str], Query()] = None,
    standard: Annotated[Optional[str], Query()] = None,
    subject: Annotated[Optional[str], Query()] = None,
):
    try:
        rows = await asyncio.to_thread(fetch_filtered_rows, file_key, search, standard, subject)
        filename_base = build_filename_base(file_key, search)
        questions = [row_to_clean_download_dict(r) for r in rows]

        text_buffer = StringIO()
        text_buffer.write("=" * 60 + "\n")
        text_buffer.write(f" QUIZ QUESTIONS EXPORT: {filename_base} (Total: {len(questions)})\n")
        text_buffer.write("=" * 60 + "\n\n")
        for idx, q in enumerate(questions, 1):
            text_buffer.write(f"Q{idx}. {q['dy_question']}\n")
            text_buffer.write(f"   1. {q['dy_ans_1']}\n")
            text_buffer.write(f"   2. {q['dy_ans_2']}\n")
            text_buffer.write(f"   3. {q['dy_ans_3']}\n")
            text_buffer.write(f"   4. {q['dy_ans_4']}\n")
            text_buffer.write(f"Correct Answer Option: {q['dy_correct_ans']}\n")
            text_buffer.write(f"Explanation: {q['dy_explain']}\n")
            text_buffer.write("-" * 60 + "\n\n")

        stream = BytesIO(text_buffer.getvalue().encode("utf-8"))
        return StreamingResponse(stream, media_type="text/plain", headers={
            "Content-Disposition": f"attachment; filename={filename_base}.txt",
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache", "Expires": "0",
        })
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
