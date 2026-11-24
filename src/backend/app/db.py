"""SQLite access. One connection per thread; WAL mode for concurrent reads."""
import json
import sqlite3
import threading
from datetime import datetime, timezone

from .config import get_settings

_local = threading.local()

SCHEMA = """
CREATE TABLE IF NOT EXISTS patients (
    patient_id TEXT PRIMARY KEY,
    full_name TEXT NOT NULL,
    dob TEXT, age INTEGER, sex TEXT, blood_group TEXT, city TEXT,
    phone TEXT, insurance_id TEXT,
    conditions TEXT, medications TEXT, allergies TEXT,
    smoker INTEGER, bp_sys INTEGER, bp_dia INTEGER, heart_rate INTEGER,
    bmi REAL, hba1c REAL, ldl INTEGER, last_visit TEXT
);
CREATE TABLE IF NOT EXISTS encounters (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id TEXT NOT NULL, visit_date TEXT, reason TEXT, diagnosis TEXT, notes TEXT
);
CREATE INDEX IF NOT EXISTS idx_enc_patient ON encounters(patient_id);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, actor TEXT, action TEXT, detail TEXT
);
"""

FTS_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS patients_fts USING fts5(
    full_name, content='patients', content_rowid='rowid', tokenize='unicode61'
);
"""


def conn() -> sqlite3.Connection:
    c = getattr(_local, "conn", None)
    if c is None:
        c = sqlite3.connect(get_settings().db_path, check_same_thread=False)
        c.row_factory = sqlite3.Row
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("PRAGMA synchronous=NORMAL")
        _local.conn = c
    return c


def init_schema() -> None:
    c = conn()
    c.executescript(SCHEMA)
    c.executescript(FTS_SQL)
    c.commit()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def audit(actor: str, action: str, detail: dict | str = "") -> None:
    """Append-only audit trail. Callers must pass already-masked detail (see safety.mask_pii)."""
    if not isinstance(detail, str):
        detail = json.dumps(detail, ensure_ascii=False)
    c = conn()
    c.execute("INSERT INTO audit_log(ts, actor, action, detail) VALUES (?,?,?,?)",
              (now_iso(), actor, action, detail[:2000]))
    c.commit()
