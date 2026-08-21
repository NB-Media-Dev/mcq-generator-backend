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

app = FastAPI(title="Quiz Generator API", version="1.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
DB_FILE = "quiz.db"

LIVE_DB_API_URL = os.getenv("LIVE_DB_API_URL")
LIVE_DB_API_TOKEN = os.getenv("LIVE_DB_API_TOKEN")

LIVE_DB_CONTENT_TYPE = os.getenv("LIVE_DB_CONTENT_TYPE", "json").strip().lower()

GENERATION_TIME_BUDGET_BASE_SECONDS = int(os.getenv("GENERATION_TIME_BUDGET_BASE_SECONDS", "60"))
GENERATION_TIME_BUDGET_PER_QUESTION_SECONDS = float(os.getenv("GENERATION_TIME_BUDGET_PER_QUESTION_SECONDS", "6"))
GENERATION_TIME_BUDGET_MAX_SECONDS = int(os.getenv("GENERATION_TIME_BUDGET_MAX_SECONDS", "1800"))

GENERATION_TIME_BUDGET_SECONDS = int(os.getenv("GENERATION_TIME_BUDGET_SECONDS", str(GENERATION_TIME_BUDGET_BASE_SECONDS)))

def compute_generation_time_budget(num_questions: int) -> int:
    budget = GENERATION_TIME_BUDGET_BASE_SECONDS + GENERATION_TIME_BUDGET_PER_QUESTION_SECONDS * max(num_questions, 0)
    return int(min(budget, GENERATION_TIME_BUDGET_MAX_SECONDS))

GENERATION_CHUNK_SIZE = int(os.getenv("GENERATION_CHUNK_SIZE", "24"))
GEMINI_MAX_INFLIGHT_PER_KEY = int(os.getenv("GEMINI_MAX_INFLIGHT_PER_KEY", "2"))
GEMINI_CONCURRENCY_ENV = os.getenv("GEMINI_CONCURRENCY", "").strip()

GEMINI_REQUEST_TIMEOUT_SECONDS = int(os.getenv("GEMINI_REQUEST_TIMEOUT_SECONDS", "90"))

GENERATION_MAX_ROUNDS = int(os.getenv("GENERATION_MAX_ROUNDS", "60"))
STAGNANT_ROUNDS_LIMIT = int(os.getenv("STAGNANT_ROUNDS_LIMIT", "10"))

GEMINI_MAX_RETRIES_PER_KEY = int(os.getenv("GEMINI_MAX_RETRIES_PER_KEY", "1"))
GEMINI_DAILY_COOLDOWN_SECONDS = int(os.getenv("GEMINI_DAILY_COOLDOWN_SECONDS", str(6 * 60 * 60)))

PUSH_CONCURRENCY = int(os.getenv("PUSH_CONCURRENCY", "5"))

EXAM_TYPE_MAP = {"daily": "daily", "schedule": "schedule", "online": "online"}

JSON_CONTENT_TYPE = "application/json"
NO_CACHE_CONTROL_VALUE = "no-store, no-cache, must-revalidate, max-age=0"
NO_CACHE_HEADERS = {
    "Cache-Control": NO_CACHE_CONTROL_VALUE,
    "Pragma": "no-cache",
    "Expires": "0",
}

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
    return sqlite3.connect(DB_FILE, check_same_thread=False)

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
        conn.commit()

init_db()

class QuestionItem(BaseModel):
    dy_type: str = Field(default="", description="The exact question-format name this item was written for, copied verbatim from the batch plan (e.g. 'Fill in the Blanks').")
    dy_question: str = Field(description="The main question text")
    dy_ans_1: str = Field(description="Option 1")
    dy_ans_2: str = Field(description="Option 2")
    dy_ans_3: str = Field(description="Option 3")
    dy_ans_4: str = Field(description="Option 4")
    dy_correct_ans: str = Field(description="The correct answer matching one of options or numeric index 1-4")
    dy_explain: str = Field(description="Clear explanation as to why this answer is correct")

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

async def _send_live_db_request(client: httpx.AsyncClient, payload: dict):
    """Fire one HTTP attempt at the live DB and normalize the response body."""
    if LIVE_DB_CONTENT_TYPE == "form":
        resp = await client.post(LIVE_DB_API_URL, data=payload,
            headers={"Authorization": f"Bearer {LIVE_DB_API_TOKEN}"}, timeout=25.0)
    else:
        resp = await client.post(LIVE_DB_API_URL, json=payload,
            headers={"Authorization": f"Bearer {LIVE_DB_API_TOKEN}", "Content-Type": JSON_CONTENT_TYPE}, timeout=25.0)
    try:
        detail = resp.json()
    except Exception:
        detail = resp.text
    print(f"[live-push] quesId={payload.get('quesId')} content_type={LIVE_DB_CONTENT_TYPE} "
          f"status={resp.status_code} sent={json.dumps(payload, ensure_ascii=False)[:300]} "
          f"received={str(detail)[:300]}")
    return resp, detail

def _evaluate_live_db_response(resp, detail, attempt: int):
    """Decide whether a response counts as success, and whether it's worth retrying."""
    http_ok = 200 <= resp.status_code < 300
    failure_reason = _body_indicates_failure(detail) if http_ok else None
    if http_ok and not failure_reason:
        return True, detail, False
    reason = failure_reason or f"HTTP {resp.status_code}"
    should_retry = resp.status_code in (429, 500, 502, 503, 504) or bool(failure_reason)
    fail_detail = {"reason": reason, "response": detail, "attempt": attempt}
    return False, fail_detail, should_retry

async def post_question_to_live_db(client: httpx.AsyncClient, payload: dict):
    last_ok, last_detail = False, "No attempt made."
    for attempt in range(1, PUSH_RETRY_ATTEMPTS + 1):
        has_more_attempts = attempt < PUSH_RETRY_ATTEMPTS
        try:
            resp, detail = await _send_live_db_request(client, payload)
        except httpx.RequestError as e:
            last_ok, last_detail = False, f"Network error contacting live DB (attempt {attempt}): {str(e)}"
            print(f"[live-push] {last_detail}")
            if has_more_attempts:
                await asyncio.sleep(PUSH_RETRY_BACKOFF_SECONDS * attempt)
                continue
            break

        ok, detail_out, should_retry = _evaluate_live_db_response(resp, detail, attempt)
        if ok:
            return True, detail_out
        last_ok, last_detail = False, detail_out
        print(f"[live-push] attempt {attempt}/{PUSH_RETRY_ATTEMPTS} failed for "
              f"quesId={payload.get('quesId')}: {detail_out['reason']}")
        if should_retry and has_more_attempts:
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
    def __init__(self, global_pairs, file_pairs, similarity_threshold: float = 0.95):
        self.similarity_threshold = similarity_threshold
        self.file_exact = {clean_text_for_comparison(text): q_id for q_id, text in file_pairs}
        self.file_norm = [(q_id, clean_text_for_comparison(text)) for q_id, text in file_pairs]

    def check(self, new_q: str):
        cleaned_new = clean_text_for_comparison(new_q)
        if not cleaned_new:
            return True, None
        matched_id = self.file_exact.get(cleaned_new)
        if matched_id is not None:
            return True, matched_id
        for q_id, cleaned_exist in self.file_norm:
            if difflib.SequenceMatcher(None, cleaned_new, cleaned_exist).ratio() >= self.similarity_threshold:
                return True, q_id
        return False, None

    def register(self, dy_ques_id: str, new_q: str):
        cleaned = clean_text_for_comparison(new_q)
        if cleaned:
            self.file_exact[cleaned] = dy_ques_id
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
MAX_OPTION_WORDS = 35

def option_is_too_long(option_text: str) -> bool:
    return len((option_text or "").split()) > MAX_OPTION_WORDS

def is_language_pure(combined_text: str, ln_code: str) -> bool:
    tamil_chars = len(TAMIL_CHAR_RE.findall(combined_text))
    latin_chars = len(LATIN_CHAR_RE.findall(combined_text))
    total = tamil_chars + latin_chars
    if total == 0:
        return True
    if ln_code == "LN01":
        return latin_chars == 0 or (latin_chars / total) <= 0.15
    return (tamil_chars / total) <= 0.05

NO_SOURCE_CITATION_INSTRUCTION = (
    "CRITICAL — NEVER cite or refer to the source material's location anywhere in dy_question, "
    "dy_ans_1..dy_ans_4, or dy_explain. Do not write things like 'as given on page 4', 'refer to "
    "lesson 3', 'as per the textbook', 'according to this chapter/unit/PDF/document/page/lesson', "
    "'as shown above/below', or any similar reference to where the content came from. Write the "
    "question and explanation as standalone, self-contained content, purely about the subject "
    "matter itself, with no mention of the book, page, lesson, chapter, unit, or document at all."
)
_SOURCE_CITATION_MATERIAL = r'(?:text\s?book|book|pdf|document|page|lesson|chapter|unit|material)'
SOURCE_CITATION_RE = re.compile(
    r'(?:\(?\s*(?:as\s+(?:given|shown|mentioned|stated|discussed)\s+(?:in|on|above|below)?\s*)?'
    r'(?:refer(?:red)?\s+to\s*)?(?:page|pg\.?|lesson|chapter|unit|section|ch\.?)\s*[:\-]?\s*\d+\s*\)?'
    rf'|as\s+per\s+(?:the\s+)?{_SOURCE_CITATION_MATERIAL}'
    rf'|according\s+to\s+(?:the\s+)?{_SOURCE_CITATION_MATERIAL}'
    rf'|as\s+(?:given|shown|discussed|mentioned|stated)\s+in\s+(?:the\s+)?{_SOURCE_CITATION_MATERIAL})',
    re.IGNORECASE
)

def sanitize_generated_text(text: Optional[str]) -> Optional[str]:
    if not text:
        return text
    cleaned = SOURCE_CITATION_RE.sub('', text)
    cleaned = re.sub(r'[ \t]{2,}', ' ', cleaned)
    cleaned = re.sub(r'\s{1,20}([.,;:])', r'\1', cleaned)
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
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

NUMERICAL_THEORY_SUBJECT_KEYWORDS = ("MATH", "ACCOUNT")
NUMERICAL_SPLIT_RATIO = 0.6
THEORY_SPLIT_RATIO = 1 - NUMERICAL_SPLIT_RATIO

def subject_requires_numerical_theory_split(subject: str) -> bool:
    sub_upper = (subject or "").upper()
    return any(keyword in sub_upper for keyword in NUMERICAL_THEORY_SUBJECT_KEYWORDS)

def build_numerical_theory_instruction(subject: str) -> str:
    if not subject_requires_numerical_theory_split(subject):
        return ""
    return (
        f" SUBJECT-SPECIFIC CONTENT MIX: This is a {subject} paper, so within this batch of questions "
        f"aim for roughly {int(NUMERICAL_SPLIT_RATIO * 100)}% numerical/problem-solving questions -- the "
        f"candidate must calculate a value, solve an equation, work out a sum, or apply a formula to "
        f"specific numbers/figures drawn from the material -- and roughly {int(THEORY_SPLIT_RATIO * 100)}% "
        f"theory/conceptual questions -- definitions, properties, formula recall, or concept "
        f"identification with no calculation required. Base which questions are numerical purely on "
        f"what the source material actually contains (numbers, worked examples, formulas, ledger/account "
        f"entries, equations); never invent numeric data that isn't grounded in the notes. If the "
        f"provided material genuinely has no numerical content to draw from, skip this ratio and generate "
        f"theory questions instead rather than fabricating calculations."
    )

QUESTION_TYPES = [
    {"name": "Choose the Correct Answer (MCQ)", "instruction": "Write a straightforward multiple-choice question with one clearly correct answer among the 4 options."},
    {"name": "Fill in the Blanks", "instruction": "Write dy_question as a sentence from the material with a blank shown as '_____' that needs to be filled in; the 4 options are candidate words/phrases to fill the blank."},
    {"name": "True or False", "instruction": "Write dy_question as a factual statement from the material. The 4 options must be: option 1 = 'True', option 2 = 'False', option 3 = 'Partially True', option 4 = 'Cannot be determined'. dy_correct_ans must be 1 or 2 only."},
    {"name": "Who / What / Where", "instruction": "Write dy_question beginning with Who, What, or Where to ask about a key fact, person, place, or concept from the material; the 4 options are candidate short answers."},
    {"name": "Match the Following", "instruction": "Write dy_question as a 'Match the following' question with exactly 4 items in List I and 4 in List II. Layout on separate lines:\nList I\n(A) <item>\n(B) <item>\n(C) <item>\n(D) <item>\nList II\n(1) <item>\n(2) <item>\n(3) <item>\n(4) <item>\nEach of dy_ans_1..dy_ans_4 must be a complete matching combination like 'A-1, B-2, C-3, D-4'."},
]

def distribute_counts(total: int, buckets: int) -> List[int]:
    if buckets <= 0 or total <= 0:
        return [0] * max(buckets, 0)
    base, rem = divmod(total, buckets)
    return [base + (1 if i < rem else 0) for i in range(buckets)]

def split_target_into_chunks(target: int, chunk_size: int) -> List[int]:
    """Split `target` into pieces each at most `chunk_size`, summing back to target."""
    if target <= 0 or chunk_size <= 0:
        return []
    num_chunks = math.ceil(target / chunk_size)
    return [c for c in distribute_counts(target, num_chunks) if c > 0]

RETRY_DELAY_RE = re.compile(r"'retryDelay':\s*'(\d+(?:\.\d+)?)s'")
QUOTA_ERROR_MARKERS = ("RESOURCE_EXHAUSTED", "429")
DAILY_QUOTA_MARKERS = ("PerDay", "per day", "GenerateRequestsPerDayPerProjectPerModel")

def _parse_retry_delay_seconds(error_msg, default: float = 5.0) -> float:
    m = RETRY_DELAY_RE.search(str(error_msg))
    return float(m.group(1)) if m else default

def _is_quota_error(error_msg) -> bool:
    s = str(error_msg)
    return any(marker in s for marker in QUOTA_ERROR_MARKERS)

def _is_daily_quota_error(error_msg) -> bool:
    s = str(error_msg)
    return any(marker in s for marker in DAILY_QUOTA_MARKERS)

_KEY_COOLDOWN_UNTIL: dict = {}

def _key_is_cooling_down(key: str) -> bool:
    until = _KEY_COOLDOWN_UNTIL.get(key)
    return bool(until and time.time() < until)

def _put_key_on_cooldown(key: str, seconds: int, label: str = "") -> None:
    _KEY_COOLDOWN_UNTIL[key] = time.time() + seconds
    print(f"[quota] {label or 'key'} put on cooldown for {seconds}s (daily quota exhausted).")

async def _get_cached_pdf_file(client, key: str, pdf_bytes: bytes, cache: dict, lock: Optional[asyncio.Lock] = None):
    """
    Upload the PDF to the Gemini Files API once per key and reuse it for
    every subsequent chunk request on that key. Guarded by a per-key lock
    so concurrent chunks racing for the same key don't each upload their
    own duplicate copy of the file.
    """
    cached = cache.get(key)
    if cached is not None:
        return cached
    if lock is None:
        lock = asyncio.Lock()
    async with lock:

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

def _build_type_plan_clause(type_plan) -> str:
    """
    type_plan: list of (category_dict, count) pairs, count > 0 for each.
    Renders one instruction block per type so a SINGLE Gemini call can
    produce a mixed batch across several question formats at once, instead
    of needing one HTTP call per format. Each item must set dy_type to the
    exact type name shown here so the caller can route it back correctly.
    """
    lines = []
    for category, count in type_plan:
        lines.append(f"- {count} question(s) of type \"{category['name']}\": {category['instruction']}")
    plan_text = "\n".join(lines)
    return (
        f" QUESTION FORMAT PLAN FOR THIS BATCH -- follow it exactly, producing exactly this many of each type "
        f"(no more, no fewer per type):\n{plan_text}\n"
        f"For every item you output, set dy_type to the exact type name it was written for, copied verbatim "
        f"from the list above (e.g. \"Fill in the Blanks\"). Regardless of type, dy_question must contain the "
        f"full question text needed to answer it (including any statement, blank sentence, assertion/reason "
        f"pair, or list items), dy_ans_1..dy_ans_4 must contain the 4 answer options, and dy_correct_ans must "
        f"indicate which option is correct."
    )

def _build_gemini_chunk_config(type_plan, language_name, extra_content_instruction):
    """Build the GenerateContentConfig (system instruction + schema) for one chunk call."""
    needed_count = sum(cnt for _, cnt in type_plan)
    format_clause = _build_type_plan_clause(type_plan)
    return types.GenerateContentConfig(
        response_mime_type=JSON_CONTENT_TYPE,
        response_schema=QuestionList,
        system_instruction=(
            f"Extract EXACTLY {needed_count} UNIQUE multiple-choice questions from this PDF page range. "
            f"Each must have 4 distinct options and a clear explanation in 'dy_explain'."
            f"{format_clause} {NO_SOURCE_CITATION_INSTRUCTION} {CONCISE_LENGTH_INSTRUCTION}"
            f"{extra_content_instruction} "
            f"Write the question, all 4 options, and the explanation ENTIRELY in {language_name} script. "
            f"Do not switch languages partway through, and do not add parenthetical translations or "
            f"English glosses inside Tamil text (or vice versa). Technical terms that have no natural "
            f"translation may keep their standard short form (e.g. RAM, GDP), but do not add explanatory "
            f"English phrases next to Tamil words." + (TAMIL_ACCURACY_INSTRUCTION if language_name == "Tamil" else "")
        )
    )

def _build_gemini_chunk_prompt(type_plan, avoid_questions, language_name):
    """Build the user-turn prompt text for one chunk call."""
    needed_count = sum(cnt for _, cnt in type_plan)
    avoid_clause = ""
    if avoid_questions:
        joined = "\n".join(f"- {q}" for q in avoid_questions[-100:])
        avoid_clause = f"\n\nDO NOT generate any questions that rephrase or match these existing questions:\n{joined}"
    return f"Generate {needed_count} unique questions in {language_name}, following the format plan exactly.{avoid_clause}"

async def _resolve_pdf_part(client, key, pdf_chunk_bytes, pdf_file_cache, pdf_file_locks):
    """Reuse an already-uploaded Files API handle for this key when possible, else inline the bytes."""
    if pdf_file_cache is not None:
        lock = (pdf_file_locks or {}).get(key)
        cached_file = await _get_cached_pdf_file(client, key, pdf_chunk_bytes, pdf_file_cache, lock)
        if cached_file is not None:
            return cached_file
    return types.Part.from_bytes(data=pdf_chunk_bytes, mime_type="application/pdf")

_GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.0-flash"]

async def _call_gemini_once(client, contents, config, call_timeout):
    """A single network call to Gemini; tries 2.5-flash first, falls back to 2.0-flash."""
    last_err = None
    for model in _GEMINI_MODELS:
        try:
            response = await asyncio.wait_for(
                client.aio.models.generate_content(model=model, contents=contents, config=config),
                timeout=call_timeout,
            )
            if response.parsed:
                return response.parsed
            if response.text:
                return QuestionList.model_validate_json(response.text)
            return QuestionList(questions=[])
        except asyncio.TimeoutError:
            raise
        except Exception as e:
            err_str = str(e)
            if any(m in err_str for m in ("not found", "not supported", "INVALID_ARGUMENT", "MODEL_NOT_FOUND",
                                           "does not support", "billing", "USER_PROJECT_DENIED")):
                print(f"[model-fallback] {model} failed ({err_str[:120]}), trying next model...")
                last_err = e
                continue
            raise
    raise last_err or RuntimeError("All Gemini models failed")

def _classify_gemini_error(label, key, err_str, attempt, max_retries_per_key, deadline_ts):
    """
    Classify an exception raised by the Gemini SDK. Returns (action, detail):
      ("retry", delay_seconds) -- caller should sleep then retry the same key
      ("next",  err_str)       -- this key is exhausted/rate-limited; try the next key
      ("fatal", err_str)       -- non-quota error; caller should give up entirely
    """
    if not _is_quota_error(err_str):
        print(f"[gemini-error] {label} non-quota error (attempt {attempt+1}): {err_str[:600]}")
        return "next", err_str
    if _is_daily_quota_error(err_str):
        _put_key_on_cooldown(key, GEMINI_DAILY_COOLDOWN_SECONDS, label=label)
        return "next", err_str
    if attempt < max_retries_per_key:
        delay = min(_parse_retry_delay_seconds(err_str, default=3.0), 10.0)
        if deadline_ts is None or time.time() + delay < deadline_ts:
            print(f"[quota] {label} rate-limited, retrying in {delay:.1f}s "
                  f"(attempt {attempt + 1}/{max_retries_per_key})")
            return "retry", delay + 0.3
    print(f"[quota] {label} exhausted retries for this chunk, trying next key...")
    return "next", err_str

async def _attempt_key_for_chunk(label, key, client, contents, config, max_retries_per_key, deadline_ts):
    """
    Run the retry loop for a single API key. Returns (status, payload):
      "success"  -- payload is the QuestionList
      "deadline" -- overall deadline passed; caller must stop entirely
      "fatal"    -- non-quota error; caller must stop entirely with an empty result
      "next"     -- this key is exhausted; caller should try the next key
    """
    last_err = None
    for attempt in range(max_retries_per_key + 1):
        if deadline_ts is not None and time.time() >= deadline_ts:
            return "deadline", None
        call_timeout = GEMINI_REQUEST_TIMEOUT_SECONDS
        if deadline_ts is not None:
            call_timeout = max(2.0, min(call_timeout, deadline_ts - time.time()))
        try:
            return "success", await _call_gemini_once(client, contents, config, call_timeout)
        except asyncio.TimeoutError:
            last_err = f"{label} request timed out after {call_timeout:.0f}s"
            print(f"[timeout] {last_err}, trying next key if available...")
            return "next", last_err
        except Exception as e:
            action, detail = _classify_gemini_error(label, key, str(e), attempt, max_retries_per_key, deadline_ts)
            if action == "retry":
                await asyncio.sleep(detail)
                continue
            return action, detail
    return "next", last_err

async def _async_call_gemini_chunk(
    key_pool, pdf_chunk_bytes, type_plan, avoid_questions, language_name,
    max_retries_per_key=GEMINI_MAX_RETRIES_PER_KEY,
    pdf_file_cache=None, pdf_file_locks=None, key_start_index=0, deadline_ts=None,
    extra_content_instruction="",
):
    pool_size = len(key_pool)
    if pool_size == 0:
        return QuestionList(questions=[])

    config = _build_gemini_chunk_config(type_plan, language_name, extra_content_instruction)
    prompt_text = _build_gemini_chunk_prompt(type_plan, avoid_questions, language_name)

    start = key_start_index % pool_size
    rotated_pool = key_pool[start:] + key_pool[:start]

    last_err = None
    any_key_usable = False

    for label, key, client in rotated_pool:
        if _key_is_cooling_down(key):
            continue
        if deadline_ts is not None and time.time() >= deadline_ts:
            break
        any_key_usable = True

        pdf_part = await _resolve_pdf_part(client, key, pdf_chunk_bytes, pdf_file_cache, pdf_file_locks)
        contents = [pdf_part, prompt_text]

        status, payload = await _attempt_key_for_chunk(
            label, key, client, contents, config, max_retries_per_key, deadline_ts
        )
        if status == "success":
            return payload
        if status in ("deadline", "fatal"):
            return QuestionList(questions=[])
        last_err = payload  

    if not any_key_usable:
        print("[quota] No usable key for this chunk (all on cooldown, or the time budget ran out).")
    else:
        print(f"[quota] All usable API key(s) exhausted/timed out for this chunk. Last error: {str(last_err)[:300]}")
    return QuestionList(questions=[])

def build_mixed_batches(pending_names, target_by_name, type_breakdown, name_to_category, chunk_size):
    """
    Instead of one Gemini call per question-type category (which meant a
    10-question request could fire 10 separate HTTP calls -- the direct
    cause of provider rate-limit / "too many requests" errors), pack the
    outstanding deficits from ALL pending types into as few batches as
    possible, each batch capped at `chunk_size` total questions but free to
    mix several types together in one call.
    """
    pieces = []
    for name in pending_names:
        deficit = target_by_name[name] - type_breakdown[name]
        if deficit <= 0:
            continue
        for cnt in split_target_into_chunks(deficit, chunk_size):
            pieces.append((name_to_category[name], cnt))

    batches, current_batch, current_total = [], [], 0
    for category, cnt in pieces:
        if current_batch and current_total + cnt > chunk_size:
            batches.append(current_batch)
            current_batch, current_total = [], 0
        current_batch.append((category, cnt))
        current_total += cnt
    if current_batch:
        batches.append(current_batch)
    return batches

def _over_ask_plan(type_plan, ratio=0.5, min_extra=2):
    return [(category, cnt + max(min_extra, math.ceil(cnt * ratio))) for category, cnt in type_plan]

async def _dispatch_round(
    key_pool, pdf_bytes, batches, avoid_texts_snapshot, language_name,
    semaphore, pdf_file_cache, pdf_file_locks, round_deadline,
    extra_content_instruction="",
):
    """
    Fire every mixed-type batch in `batches` CONCURRENTLY (bounded by
    `semaphore`, itself capped by key count so we don't outrun the
    provider's per-key rate limit), and wait until either all finish or
    `round_deadline` (an absolute time.time() timestamp) passes. Whatever
    hasn't finished by then is cancelled -- we return only the calls that
    completed in time, so a couple of slow calls never hold up the batch.
    Returns a flat list of QuestionList results (items carry their own
    dy_type, so the caller doesn't need per-call bookkeeping).
    """
    async def run_one(idx, batch):
        if not batch:
            return None
        over_asked = _over_ask_plan(batch)
        key_start = idx % max(len(key_pool), 1)
        async with semaphore:
            if time.time() >= round_deadline:
                return None
            result = await _async_call_gemini_chunk(
                key_pool, pdf_bytes, over_asked, avoid_texts_snapshot, language_name,
                pdf_file_cache=pdf_file_cache,
                pdf_file_locks=pdf_file_locks, key_start_index=key_start,
                deadline_ts=round_deadline, extra_content_instruction=extra_content_instruction,
            )
        return result

    tasks = [asyncio.ensure_future(run_one(i, batch)) for i, batch in enumerate(batches)]
    if not tasks:
        return []

    remaining = round_deadline - time.time()
    if remaining <= 0:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        return []

    done, pending = await asyncio.wait(tasks, timeout=remaining)
    for t in pending:
        t.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)

    results = []
    for t in done:
        try:
            results.append(t.result())
        except Exception:
            pass
    return results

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

def _make_gemini_client(api_key: str):

    try:
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=GEMINI_REQUEST_TIMEOUT_SECONDS * 1000),
        )
    except Exception:
        return genai.Client(api_key=api_key)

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
            labels[k] = f"free key {free_idx}"
            free_idx += 1
    single = os.getenv("GEMINI_API_KEY", "").strip()
    if single and single not in ordered_keys:
        ordered_keys.append(single)
        labels[single] = "key (GEMINI_API_KEY)"
    return [(labels[k], k, _make_gemini_client(k)) for k in ordered_keys]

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

GENERATION_JOBS: dict = {}
GENERATION_JOBS_MAX_AGE_SECONDS = 60 * 60 * 2
_BACKGROUND_TASKS: set = set()

def _spawn_background_task(coro) -> asyncio.Task:
    task = asyncio.create_task(coro)
    _BACKGROUND_TASKS.add(task)
    task.add_done_callback(_BACKGROUND_TASKS.discard)
    return task

def _prune_old_jobs():
    now = time.time()
    stale = [jid for jid, j in GENERATION_JOBS.items() if now - j.get("created_at", now) > GENERATION_JOBS_MAX_AGE_SECONDS]
    for jid in stale:
        GENERATION_JOBS.pop(jid, None)

def _ensure_key_pool_ready(key_pool):
    """Validate that at least one Gemini key is configured and usable right now."""
    if not key_pool:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="No Gemini API key configured. Set GEMINI_API_KEY_PAID and/or GEMINI_API_KEYS "
                   "(comma-separated) -- or the legacy single GEMINI_API_KEY -- in your terminal "
                   "before starting the server, e.g. $env:GEMINI_API_KEY_PAID=\"...\"")
    if all(_key_is_cooling_down(k) for _, k, _ in key_pool):
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="All configured Gemini API keys are currently on cooldown from earlier daily-quota "
                   "exhaustion. Add another key, wait for the quota to reset, or enable billing on one key.")

def _resolve_generation_inputs(dy_code, dy_ques_prefix, difficulty):
    """Validate/clean the raw form inputs for a generation job."""
    dy_code_clean = validate_and_clean_dy_code(dy_code)
    custom_dy_ques_prefix = validate_and_clean_dy_ques_prefix(dy_ques_prefix)
    clean_difficulty = (difficulty or "EASY").strip().upper()
    if clean_difficulty not in ("EASY", "MODERATE", "HARD"):
        clean_difficulty = "EASY"
    return dy_code_clean, custom_dy_ques_prefix, clean_difficulty

def _resolve_file_group(existing_group, dy_code_clean, board, standard, subject):
    """Reuse an existing file's board/standard/subject if this dy_code already has
    one, otherwise derive a fresh file group from the submitted form fields."""
    if existing_group:
        return existing_group  
    return dy_code_clean, board.upper().strip(), standard.strip(), subject.upper().strip()

def _ensure_language_compatible(existing_ln_codes, ln_code, file_key, language_name):
    """A dy_code group must stay single-language; reject a mismatched upload."""
    if existing_ln_codes and ln_code not in existing_ln_codes:
        existing_lang_name = LANGUAGE_NAMES.get(existing_ln_codes[0], existing_ln_codes[0])
        raise HTTPException(status_code=status.HTTP_409_CONFLICT,
            detail=(f"'{file_key}' already contains {existing_lang_name} questions, but this PDF was "
                    f"detected as {language_name}. Mixing languages within the same dy_code group is "
                    f"not allowed. Upload a {existing_lang_name}-medium PDF for this dy_code, or use a "
                    f"different dy_code so it doesn't merge with the existing set."))

def _max_id_suffix_by_prefix(rows, prefix):
    """Highest numeric suffix among dy_ques_ids that start with an exact custom prefix."""
    max_num = 0
    for (q_id,) in rows:
        q_id_str = str(q_id)
        if q_id_str.startswith(prefix):
            suffix = q_id_str[len(prefix):]
            if suffix.isdigit():
                max_num = max(max_num, int(suffix))
    return max_num

def _max_id_suffix_by_regex(rows, prefix):
    """Highest numeric suffix among dy_ques_ids that contain an auto-derived subject prefix."""
    max_num = 0
    for (q_id,) in rows:
        match = re.search(rf'{prefix}(\d+)', str(q_id), re.IGNORECASE)
        if match:
            max_num = max(max_num, int(match.group(1)))
    return max_num

def _load_generation_db_context(file_key, custom_dy_ques_prefix, clean_subject, clean_standard, clean_board):
    """
    One synchronous DB round-trip that gathers everything the generation job
    needs before it starts calling Gemini: existing question text (for dedup),
    the next available id suffix, and any language already used by this file.
    """
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT dy_ques_id, dy_question FROM quiz_questions")
        global_pairs = [(row[0], row[1].strip()) for row in cursor.fetchall()]
        cursor.execute("SELECT dy_ques_id, dy_question FROM quiz_questions WHERE file_key = ?", (file_key,))
        file_pairs = [(row[0], row[1].strip()) for row in cursor.fetchall()]

        if custom_dy_ques_prefix:
            id_prefix = custom_dy_ques_prefix
            cursor.execute("SELECT dy_ques_id FROM quiz_questions WHERE dy_ques_id LIKE ?", (f"{custom_dy_ques_prefix}%",))
            max_num = _max_id_suffix_by_prefix(cursor.fetchall(), custom_dy_ques_prefix)
        else:
            id_prefix = get_subject_prefix(clean_subject)
            cursor.execute(
                "SELECT dy_ques_id FROM quiz_questions WHERE dy_ques_id LIKE ? AND standard = ? AND subject = ? AND board = ?",
                (f"%{id_prefix}%", clean_standard, clean_subject, clean_board)
            )
            max_num = _max_id_suffix_by_regex(cursor.fetchall(), id_prefix)

        cursor.execute("SELECT DISTINCT ln_code FROM quiz_questions WHERE file_key = ?", (file_key,))
        existing_ln_codes = [r[0] for r in cursor.fetchall()]
        return global_pairs, file_pairs, id_prefix, max_num, existing_ln_codes

class _GenerationContext:
    """Read-mostly configuration shared across one generation job's rounds and
    per-question processing. Kept separate from _GenerationState so it's clear
    at a glance which fields are ever mutated mid-run."""
    def __init__(self, type_order, name_to_category, ln_code, language_name, clean_standard,
                 prefix, dy_code_clean, custom_dy_ques_prefix, clean_subject, clean_board,
                 file_key, clean_difficulty, num_questions):
        self.type_order = type_order
        self.name_to_category = name_to_category
        self.ln_code = ln_code
        self.language_name = language_name
        self.clean_standard = clean_standard
        self.prefix = prefix
        self.dy_code_clean = dy_code_clean
        self.custom_dy_ques_prefix = custom_dy_ques_prefix
        self.clean_subject = clean_subject
        self.clean_board = clean_board
        self.file_key = file_key
        self.clean_difficulty = clean_difficulty
        self.num_questions = num_questions
        self.DB_DY_PATTERN = 1
        self.DB_DY_SECONDS = 18

class _GenerationState:
    """Mutable accumulators threaded through the round loop and per-question processing."""
    def __init__(self, dedup, avoid_texts, current_seq, created_at, type_breakdown, target_by_name):
        self.dedup = dedup
        self.avoid_texts = avoid_texts
        self.current_seq = current_seq
        self.created_at = created_at
        self.type_breakdown = type_breakdown
        self.target_by_name = target_by_name
        self.records_to_insert = []
        self.added_questions: List[dict] = []
        self.duplicate_hits: List[dict] = []
        self.language_rejects: List[dict] = []
        self.length_rejects: List[dict] = []

    def add_reject(self, kind, q_text, matched_id=None):
        entry = {"attempted_question": q_text}
        if kind == "duplicate":
            entry["matched_dy_ques_id"] = matched_id
            self.duplicate_hits.append(entry)
        elif kind == "corruption":
            entry["reason"] = "script_corruption"
            self.language_rejects.append(entry)
        elif kind == "language":
            self.language_rejects.append(entry)
        else:  
            self.length_rejects.append(entry)
        self.avoid_texts.append(q_text)

    def accept_question(self, q, q_text, category_name, ctx):
        self.current_seq += 1
        seq = self.current_seq
        dy_ques_id = (f"{ctx.custom_dy_ques_prefix}{seq:02d}" if ctx.custom_dy_ques_prefix
                      else f"AI{ctx.clean_standard}{ctx.prefix.upper()}{seq:03d}")
        normalized_ans = normalize_correct_answer(q.dy_correct_ans, q.dy_ans_1, q.dy_ans_2, q.dy_ans_3, q.dy_ans_4)
        self.records_to_insert.append((
            dy_ques_id, ctx.dy_code_clean, ctx.ln_code, str(seq), ctx.DB_DY_PATTERN, ctx.DB_DY_SECONDS,
            q_text, "", q.dy_ans_1, q.dy_ans_2, q.dy_ans_3, q.dy_ans_4, normalized_ans,
            q.dy_explain, "", self.created_at, None, ctx.clean_subject, ctx.clean_standard,
            ctx.clean_board, ctx.file_key, ctx.clean_difficulty, ctx.custom_dy_ques_prefix or ""
        ))
        self.dedup.register(dy_ques_id, q_text)
        self.avoid_texts.append(q_text)
        self.added_questions.append({"dy_ques_id": dy_ques_id, "dy_question": q_text, "question_type": category_name})
        self.type_breakdown[category_name] += 1

def _resolve_category_name(raw_type, lower_name_lookup, type_breakdown, target_by_name, type_order):
    """
    Match the model's dy_type back to one of our known type names. Falls back to
    whichever pending type still has the largest remaining deficit, so a
    mislabeled item is still used instead of thrown away.
    """
    candidate = lower_name_lookup.get((raw_type or "").strip().lower())
    if candidate and type_breakdown[candidate] < target_by_name[candidate]:
        return candidate
    pending_now = [n for n in type_order if type_breakdown[n] < target_by_name[n]]
    if not pending_now:
        return None
    return max(pending_now, key=lambda n: target_by_name[n] - type_breakdown[n])

def _sanitize_question_text_fields(q):
    """Normalize Tamil text and strip source citations from every text field on q."""
    q_text = sanitize_generated_text(normalize_tamil(q.dy_question))
    q.dy_ans_1 = sanitize_generated_text(normalize_tamil(q.dy_ans_1))
    q.dy_ans_2 = sanitize_generated_text(normalize_tamil(q.dy_ans_2))
    q.dy_ans_3 = sanitize_generated_text(normalize_tamil(q.dy_ans_3))
    q.dy_ans_4 = sanitize_generated_text(normalize_tamil(q.dy_ans_4))
    q.dy_explain = sanitize_generated_text(normalize_tamil(q.dy_explain))
    return q_text

def _quality_reject_reason(q_text, q, category_name, ln_code):
    """Check language purity, script corruption, and option length.
    Returns a rejection reason string, or None if the question passes all checks."""
    combined_text = " ".join([q_text, q.dy_ans_1, q.dy_ans_2, q.dy_ans_3, q.dy_ans_4, q.dy_explain])
    if not is_language_pure(combined_text, ln_code):
        return "language"
    if ln_code == "LN01" and has_tamil_corruption(combined_text):
        return "corruption"
    if category_name not in LONG_OPTION_EXEMPT_TYPES and any(
        option_is_too_long(opt) for opt in (q.dy_ans_1, q.dy_ans_2, q.dy_ans_3, q.dy_ans_4)
    ):
        return "length"
    return None

def _process_one_candidate(q, state, ctx, lower_name_lookup):
    """Validate, sanitize, and (if it passes every check) accept a single candidate question."""
    resolved_name = _resolve_category_name(
        q.dy_type, lower_name_lookup, state.type_breakdown, state.target_by_name, ctx.type_order
    )
    if resolved_name is None:
        return
    if state.type_breakdown[resolved_name] >= state.target_by_name[resolved_name]:
        return

    q_text = _sanitize_question_text_fields(q)
    if not q_text:
        return

    reject_reason = _quality_reject_reason(q_text, q, resolved_name, ctx.ln_code)
    if reject_reason:
        state.add_reject(reject_reason, q_text)
        return

    is_dup, matched_id = state.dedup.check(q_text)
    if is_dup:
        state.add_reject("duplicate", q_text, matched_id)
        return

    state.accept_question(q, q_text, resolved_name, ctx)

def _process_round_results(round_results, state, ctx):
    """Walk every question returned by a round's Gemini calls and try to accept each one."""
    lower_name_lookup = {n.lower(): n for n in ctx.type_order}
    for result in round_results:
        if result is None:
            continue
        for q in result.questions:
            if len(state.added_questions) >= ctx.num_questions:
                return
            _process_one_candidate(q, state, ctx, lower_name_lookup)

def _redistribute_targets(state, ctx, redistribute_cursor):
    """Once every type has hit its original target but we're still short overall,
    put all remaining deficit onto MCQ type only — it's the most reliable and
    fastest for Gemini to produce without quality issues."""
    deficit = ctx.num_questions - len(state.added_questions)
    if deficit <= 0:
        return redistribute_cursor, []
    mcq_name = ctx.type_order[0]
    state.target_by_name[mcq_name] += deficit
    redistribute_cursor += deficit
    pending_names = [n for n in ctx.type_order if state.type_breakdown[n] < state.target_by_name[n]]
    return redistribute_cursor, pending_names

def _check_stop_conditions(key_pool, stagnant_rounds, generation_deadline):
    """Return (should_stop, quota_exhausted, content_exhausted) for the round loop."""
    if time.time() >= generation_deadline:
        return True, False, False
    if all(_key_is_cooling_down(k) for _, k, _ in key_pool):
        return True, True, False
    if stagnant_rounds >= STAGNANT_ROUNDS_LIMIT:
        return True, False, True
    return False, False, False

def _resolve_pending_names(state, ctx, redistribute_cursor):
    """List the question types still under target, redistributing any remaining deficit
    across types once every original target has already been met."""
    pending_names = [n for n in ctx.type_order if state.type_breakdown[n] < state.target_by_name[n]]
    if pending_names:
        return pending_names, redistribute_cursor
    redistribute_cursor, pending_names = _redistribute_targets(state, ctx, redistribute_cursor)
    return pending_names, redistribute_cursor

async def _run_generation_rounds(state, ctx, key_pool, pdf_bytes, semaphore, pdf_file_cache, pdf_file_locks,
                                  generation_deadline, numerical_theory_instruction, set_progress):
    """Drive the wave-by-wave Gemini calls until the target count is hit, the time
    budget runs out, every key is exhausted, or several rounds in a row add nothing new."""
    round_num = 0
    redistribute_cursor = 0
    quota_exhausted_flag = False
    content_exhausted_flag = False
    stagnant_rounds = 0

    while len(state.added_questions) < ctx.num_questions and round_num < GENERATION_MAX_ROUNDS:
        should_stop, quota_hit, content_hit = _check_stop_conditions(
            key_pool, stagnant_rounds, generation_deadline
        )
        if should_stop:
            quota_exhausted_flag, content_exhausted_flag = quota_hit, content_hit
            break

        pending_names, redistribute_cursor = _resolve_pending_names(state, ctx, redistribute_cursor)
        if not pending_names:
            break

        round_num += 1
        chunk_size = GENERATION_CHUNK_SIZE if round_num == 1 else max(3, GENERATION_CHUNK_SIZE // 2)
        set_progress(wave=round_num, stage=f"Generating questions (round {round_num})")

        batches = build_mixed_batches(
            pending_names, state.target_by_name, state.type_breakdown, ctx.name_to_category, chunk_size
        )
        avoid_snapshot = state.avoid_texts[-150:]
        added_before_round = len(state.added_questions)

        round_results = await _dispatch_round(
            key_pool, pdf_bytes, batches, avoid_snapshot, ctx.language_name,
            semaphore, pdf_file_cache, pdf_file_locks, generation_deadline,
            extra_content_instruction=numerical_theory_instruction,
        )
        _process_round_results(round_results, state, ctx)

        set_progress(generated=len(state.added_questions))
        stagnant_rounds = 0 if len(state.added_questions) > added_before_round else stagnant_rounds + 1

    return round_num, quota_exhausted_flag, content_exhausted_flag

def _save_generated_questions(records_to_insert, file_key):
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

def _build_all_file_questions(all_file_rows, added_questions, duplicate_hits):
    """Merge freshly-saved rows with generation-run metadata (is_new / duplicate_attempts)."""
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
    return all_file_questions

def _build_quota_limited_message(state, ctx, quota_exhausted_flag, content_exhausted_flag, time_budget_hit,
                                  round_num, generation_time_budget, generation_seconds, key_pool):
    """Pick the right explanation for why fewer questions than requested were generated."""
    added = len(state.added_questions)
    if quota_exhausted_flag:
        cooling = [label for label, k, _ in key_pool if _key_is_cooling_down(k)]
        return "quota_exhausted", (
            f"Only {added} of {ctx.num_questions} requested questions were generated "
            f"because every configured Gemini key hit its daily quota mid-batch: {', '.join(cooling)}. "
            f"Add another key in GEMINI_API_KEYS/.env, wait for the daily quota to reset, or enable "
            f"billing on a key, then generate again with the same Exam Code to append the rest.")
    if content_exhausted_flag:
        return "content_exhausted", (
            f"Only {added} of {ctx.num_questions} requested questions were generated. "
            f"{STAGNANT_ROUNDS_LIMIT} rounds in a row produced no new unique questions, which means "
            f"the source PDF doesn't contain enough distinct, extractable content to produce that "
            f"many unique questions without repeating itself. Try requesting fewer questions for "
            f"this PDF, or generate again with the same Exam Code later to append more once you "
            f"have additional source material.")
    if time_budget_hit:
        return "time_budget", (
            f"Generated {added} of {ctx.num_questions} requested questions within the "
            f"{generation_time_budget}s response-time budget ({generation_seconds}s used). "
            f"Generate again with the same Exam Code to append more -- newly generated questions "
            f"are appended to the same file without duplicating what's already there.")
    return "content_exhausted", (
        f"Only {added} of {ctx.num_questions} requested questions were generated after "
        f"{round_num} rounds. This usually means the source PDF doesn't contain enough "
        f"distinct, extractable content to produce that many unique questions without repeating "
        f"itself. Try requesting fewer questions for this PDF, or generate again with the same "
        f"Exam Code later to append more once you have additional source material.")

async def _run_generation_job(job_id, pdf_bytes, board, standard, subject, num_questions, difficulty, dy_code, dy_ques_prefix):
    job = GENERATION_JOBS[job_id]

    def set_progress(**kwargs):
        job["progress"].update(kwargs)

    try:
        key_pool = _load_gemini_key_pool()
        _ensure_key_pool_ready(key_pool)

        dy_code_clean, custom_dy_ques_prefix, clean_difficulty = _resolve_generation_inputs(
            dy_code, dy_ques_prefix, difficulty
        )

        set_progress(stage="Reading PDF")
        pages_text = await asyncio.to_thread(extract_pages_from_pdf_bytes, pdf_bytes)
        total_pages = len(pages_text)
        if total_pages == 0:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not extract readable text from the provided PDF file.")

        ln_code = detect_language("\n".join(pages_text))
        language_name = LANGUAGE_NAMES.get(ln_code, "English")

        existing_group = await asyncio.to_thread(find_existing_group_by_code, dy_code_clean)
        file_key, clean_board, clean_standard, clean_subject = _resolve_file_group(
            existing_group, dy_code_clean, board, standard, subject
        )

        numerical_theory_instruction = build_numerical_theory_instruction(clean_subject)

        global_pairs, file_pairs, prefix, max_num, existing_ln_codes = await asyncio.to_thread(
            _load_generation_db_context, file_key, custom_dy_ques_prefix, clean_subject, clean_standard, clean_board
        )
        _ensure_language_compatible(existing_ln_codes, ln_code, file_key, language_name)

        dedup = DedupState(global_pairs, file_pairs)
        file_pair_ids = {q_id for q_id, _ in file_pairs}
        other_texts = [text for q_id, text in global_pairs if q_id not in file_pair_ids]
        avoid_texts = [text for _, text in file_pairs] + other_texts[-80:]

        state = _GenerationState(
            dedup=dedup, avoid_texts=avoid_texts, current_seq=max_num, created_at=datetime.now().isoformat(),
            type_breakdown={qt["name"]: 0 for qt in QUESTION_TYPES},
            target_by_name=dict(zip(
                [qt["name"] for qt in QUESTION_TYPES],
                distribute_counts(num_questions, len(QUESTION_TYPES)),
            )),
        )
        ctx = _GenerationContext(
            type_order=[qt["name"] for qt in QUESTION_TYPES],
            name_to_category={qt["name"]: qt for qt in QUESTION_TYPES},
            ln_code=ln_code, language_name=language_name, clean_standard=clean_standard, prefix=prefix,
            dy_code_clean=dy_code_clean, custom_dy_ques_prefix=custom_dy_ques_prefix,
            clean_subject=clean_subject, clean_board=clean_board, file_key=file_key,
            clean_difficulty=clean_difficulty, num_questions=num_questions,
        )

        effective_concurrency = (
            int(GEMINI_CONCURRENCY_ENV) if GEMINI_CONCURRENCY_ENV
            else max(1, len(key_pool) * GEMINI_MAX_INFLIGHT_PER_KEY)
        )
        semaphore = asyncio.Semaphore(effective_concurrency)
        pdf_file_cache: dict = {}
        pdf_file_locks = {key: asyncio.Lock() for _, key, _ in key_pool}

        set_progress(stage="Generating questions", total=num_questions, generated=0, wave=0)

        generation_time_budget = compute_generation_time_budget(num_questions)
        generation_start_time = time.time()
        save_reserve_seconds = 3.0
        generation_deadline = generation_start_time + generation_time_budget - save_reserve_seconds

        round_num, quota_exhausted_flag, content_exhausted_flag = await _run_generation_rounds(
            state, ctx, key_pool, pdf_bytes, semaphore, pdf_file_cache, pdf_file_locks,
            generation_deadline, numerical_theory_instruction, set_progress,
        )

        time_budget_hit = time.time() >= generation_deadline and len(state.added_questions) < num_questions
        generation_seconds = round(time.time() - generation_start_time, 1)

        set_progress(stage="Saving to database")
        all_file_rows = await asyncio.to_thread(_save_generated_questions, state.records_to_insert, file_key)
        all_file_questions = _build_all_file_questions(all_file_rows, state.added_questions, state.duplicate_hits)

        quota_limited = (num_questions - len(state.added_questions)) > 0
        quota_limited_reason, message = None, None
        if quota_limited:
            quota_limited_reason, message = _build_quota_limited_message(
                state, ctx, quota_exhausted_flag, content_exhausted_flag, time_budget_hit,
                round_num, generation_time_budget, generation_seconds, key_pool,
            )

        result = {
            "status": "success", "heading": f"(File Group: {file_key})", "file_key": file_key,
            "appended_to_existing_file": bool(existing_group), "dy_code": dy_code_clean,
            "dy_ques_prefix": custom_dy_ques_prefix, "difficulty": clean_difficulty,
            "generated_at": state.created_at, "language": language_name, "total_pdf_pages": total_pages,
            "count": len(all_file_questions), "newly_added_count": len(state.added_questions),
            "requested_count": num_questions,
            "duplicate_skipped_count": len(state.duplicate_hits), "language_rejected_count": len(state.language_rejects),
            "length_rejected_count": len(state.length_rejects), "type_breakdown": state.type_breakdown,
            "quota_limited": quota_limited, "quota_limited_reason": quota_limited_reason,
            "message": message, "questions": all_file_questions,
            "generation_seconds": generation_seconds, "generation_time_budget": generation_time_budget,
        }

        job["status"] = "done"
        job["result"] = result
        set_progress(stage="Done", generated=len(state.added_questions))

    except HTTPException as e:
        job["status"] = "error"
        job["error"] = e.detail
        job["error_status_code"] = e.status_code
    except Exception as e:
        job["status"] = "error"
        job["error"] = f"An unexpected error occurred: {str(e)}"
        job["error_status_code"] = 500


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
    _prune_old_jobs()
    pdf_bytes = await file.read()
    job_id = f"job_{int(time.time()*1000)}_{os.urandom(4).hex()}"
    GENERATION_JOBS[job_id] = {
        "status": "running", "created_at": time.time(),
        "progress": {"stage": "Queued", "generated": 0, "total": num_questions, "wave": 0},
        "result": None, "error": None,
    }
    _spawn_background_task(_run_generation_job(
        job_id, pdf_bytes, board, standard, subject, num_questions, difficulty, dy_code, dy_ques_prefix
    ))
    return {"status": "success", "job_id": job_id}

@app.get("/generate-questions/status")
async def generate_questions_status(job_id: Annotated[str, Query()]):
    job = GENERATION_JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown or expired job_id.")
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
    GENERATION_JOBS[job_id] = {
        "status": "running", "created_at": time.time(),
        "progress": {"stage": "Queued", "generated": 0, "total": num_questions, "wave": 0},
        "result": None, "error": None,
    }
    await _run_generation_job(job_id, pdf_bytes, board, standard, subject, num_questions, difficulty, dy_code, dy_ques_prefix)
    job = GENERATION_JOBS.pop(job_id)
    if job["status"] == "error":
        raise HTTPException(status_code=job.get("error_status_code", 500), detail=job["error"])
    return job["result"]

def _ensure_live_db_configured():
    if not LIVE_DB_API_URL or not LIVE_DB_API_TOKEN:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="LIVE_DB_API_URL / LIVE_DB_API_TOKEN are not configured on the server (.env).")

def _load_push_to_live_rows(payload: "PushToLiveRequest"):
    if payload.dy_ques_ids:
        return fetch_rows_by_dy_ques_ids(payload.dy_ques_ids)
    return fetch_filtered_rows(payload.file_key, None, None, None)

async def _push_row_to_live(client, live_order, row, payload):
    dy_ques_id = row[1]
    try:
        live_payload = row_to_live_payload(row, payload.exam_type, payload.exam_code)
        live_payload["qsOrder"] = live_order
        ok, detail = await post_question_to_live_db(client, live_payload)
    except Exception as e:
        ok, detail = False, f"Unexpected error building/sending payload: {e}"
        live_payload = {"quesId": dy_ques_id}
    await asyncio.to_thread(log_push_result, dy_ques_id, payload.exam_type, live_payload.get("quesId"), ok, detail)
    return {"dy_ques_id": dy_ques_id, "quesId": live_payload.get("quesId"), "response": detail,
            "_live_order": live_order, "_ok": ok}

async def _retry_one_failed_push(client, item, rows_to_push, payload):
    """Give a failed push one more attempt after the first pass through the batch
    finishes, so a transient error on one item doesn't block the rest."""
    dy_ques_id = item["dy_ques_id"]
    row = next((r for r in rows_to_push if r[1] == dy_ques_id), None)
    if row is None:
        return None, item
    live_payload = row_to_live_payload(row, payload.exam_type, payload.exam_code)
    live_payload["qsOrder"] = item["_live_order"]
    ok, detail = await post_question_to_live_db(client, live_payload)
    await asyncio.to_thread(log_push_result, dy_ques_id, payload.exam_type, live_payload.get("quesId"), ok, detail)
    if ok:
        return {"dy_ques_id": dy_ques_id, "quesId": live_payload.get("quesId"), "response": detail}, None
    item["response"] = detail
    return None, item

async def _retry_failed_pushes(client, failed, rows_to_push, payload):
    recovered, still_failed = [], []
    for item in failed:
        newly_pushed, unresolved = await _retry_one_failed_push(client, item, rows_to_push, payload)
        if newly_pushed:
            recovered.append(newly_pushed)
        else:
            still_failed.append(unresolved)
    return recovered, still_failed

@app.post("/push-to-live")
async def push_to_live(payload: PushToLiveRequest):
    _ensure_live_db_configured()
    if not payload.file_key and not payload.dy_ques_ids:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
            detail="Provide either file_key (push a whole batch) or dy_ques_ids (push a specific selection).")

    rows = await asyncio.to_thread(_load_push_to_live_rows, payload)
    if not rows:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="No matching questions found.")

    all_ids = [r[1] for r in rows]
    already_pushed = set()
    if not payload.force:
        already_pushed = await asyncio.to_thread(get_already_pushed, all_ids, payload.exam_type)

    rows_to_push = [r for r in rows if r[1] not in already_pushed]
    to_push = list(enumerate(rows_to_push, 1))
    pushed, failed = [], []

    async with httpx.AsyncClient() as client:
        for order, row in to_push:
            item = await _push_row_to_live(client, order, row, payload)
            (pushed if item.pop("_ok") else failed).append(item)

        if failed:
            recovered, failed = await _retry_failed_pushes(client, failed, rows_to_push, payload)
            pushed.extend(recovered)

    for item in pushed + failed:
        item.pop("_live_order", None)

    return {
        "status": "success", "exam_type": EXAM_TYPE_MAP[payload.exam_type], "total_selected": len(rows),
        "skipped_already_pushed": len(already_pushed), "pushed_count": len(pushed), "failed_count": len(failed),
        "all_pushed": len(pushed) == len(to_push) and len(failed) == 0, "pushed": pushed, "failed": failed,
    }

def _parse_uploaded_questions_json(raw: bytes):
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=f"Uploaded file is not valid JSON: {e}")

    questions = data.get("questions") if isinstance(data, dict) else data
    if not isinstance(questions, list) or not questions:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
            detail="JSON must contain a 'questions' array (or be a top-level array) with at least one question. "
                   "Each item needs dy_ques_id, dy_question, dy_ans_1..4 and dy_correct_ans.")
    return questions

REQUIRED_PUSH_JSON_FIELDS = ("dy_ques_id", "dy_question", "dy_ans_1", "dy_ans_2", "dy_ans_3", "dy_ans_4", "dy_correct_ans")

def _validate_one_json_question(idx, q, seen_ids):
    """Returns ("valid", q) or ("invalid", <invalid_item_dict>)."""
    if not isinstance(q, dict):
        return "invalid", {"index": idx, "reason": "not a JSON object"}
    missing = [f for f in REQUIRED_PUSH_JSON_FIELDS if not str(q.get(f, "")).strip()]
    if missing:
        return "invalid", {"index": idx, "dy_ques_id": q.get("dy_ques_id"),
                            "reason": f"missing/empty fields: {', '.join(missing)}"}
    if q["dy_ques_id"] in seen_ids:
        return "invalid", {"index": idx, "dy_ques_id": q.get("dy_ques_id"),
                            "reason": "duplicate dy_ques_id within uploaded file"}
    seen_ids.add(q["dy_ques_id"])
    return "valid", q

def _split_valid_and_invalid_questions(questions):
    valid_items, invalid_items = [], []
    seen_ids = set()
    for idx, q in enumerate(questions):
        kind, payload = _validate_one_json_question(idx, q, seen_ids)
        (valid_items if kind == "valid" else invalid_items).append(payload)
    if not valid_items:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No valid questions found in the uploaded JSON.")
    return valid_items, invalid_items

async def _push_json_item_to_live(client, live_order, q, exam_type, exam_code):
    dy_ques_id = q["dy_ques_id"]
    try:
        live_payload = dict_to_live_payload(q, exam_type, exam_code)
        live_payload["qsOrder"] = live_order
        ok, detail = await post_question_to_live_db(client, live_payload)
    except Exception as e:
        ok, detail = False, f"Unexpected error building/sending payload: {e}"
        live_payload = {"quesId": dy_ques_id}
    await asyncio.to_thread(log_push_result, dy_ques_id, exam_type, live_payload.get("quesId"), ok, detail)
    return {"dy_ques_id": dy_ques_id, "quesId": live_payload.get("quesId"), "response": detail, "_ok": ok}

@app.post("/push-json-to-live")
async def push_json_to_live(
    file: Annotated[UploadFile, File()],
    exam_type: Annotated[Literal["daily", "schedule", "online"], Form()],
    exam_code: Annotated[Optional[str], Form()] = None,
    force: Annotated[bool, Form()] = False,
):
    _ensure_live_db_configured()

    raw = await file.read()
    questions = _parse_uploaded_questions_json(raw)
    valid_items, invalid_items = _split_valid_and_invalid_questions(questions)

    all_ids = [q["dy_ques_id"] for q in valid_items]
    already_pushed = set()
    if not force:
        already_pushed = await asyncio.to_thread(get_already_pushed, all_ids, exam_type)

    items_to_push = [q for q in valid_items if q["dy_ques_id"] not in already_pushed]
    to_push = list(enumerate(items_to_push, 1))
    pushed, failed = [], []

    async with httpx.AsyncClient() as client:
        for order, q in to_push:
            item = await _push_json_item_to_live(client, order, q, exam_type, exam_code)
            (pushed if item.pop("_ok") else failed).append(item)

    return {
        "status": "success", "exam_type": EXAM_TYPE_MAP[exam_type], "total_in_file": len(questions),
        "valid_count": len(valid_items), "invalid_skipped": invalid_items,
        "skipped_already_pushed": len(already_pushed), "pushed_count": len(pushed), "failed_count": len(failed),
        "all_pushed": len(pushed) == len(to_push) and len(failed) == 0, "pushed": pushed, "failed": failed,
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
            rows = cursor.fetchall()

            cursor.execute("""
                SELECT q.file_key, l.exam_type, COUNT(*) as pushed_count
                FROM live_push_log l
                JOIN quiz_questions q ON q.dy_ques_id = l.dy_ques_id
                WHERE l.status = 'success'
                GROUP BY q.file_key, l.exam_type
            """)
            pushed_map = {}
            for file_k, exam_t, cnt in cursor.fetchall():
                if file_k not in pushed_map:
                    pushed_map[file_k] = {}
                pushed_map[file_k][exam_t] = cnt

            return rows, pushed_map

    try:
        rows, pushed_map = await asyncio.to_thread(fetch_history)
        files_list = [
            {
                "file_key": r[0], "standard": r[1], "subject": r[2], "board": r[3],
                "count": r[4], "generated_at": r[5], "last_updated_at": r[6],
                "pushed": pushed_map.get(r[0], {})
            } for r in rows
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
    response.headers.update(NO_CACHE_HEADERS)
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
        return StreamingResponse(stream, media_type=JSON_CONTENT_TYPE, headers={
            "Content-Disposition": f"attachment; filename={filename_base}.json",
            **NO_CACHE_HEADERS,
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
            **NO_CACHE_HEADERS,
        })
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

if __name__ == "__main__":
    server_host = os.getenv("SERVER_HOST", "127.0.0.1")
    server_port = int(os.getenv("SERVER_PORT", "8000"))
    uvicorn.run(app, host=server_host, port=server_port)