"""SQLite schema, seeding from the CSVs, and tiny settings helpers (Data layer)."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

import config
from core.textutil import normalize_invoice_number

SCHEMA = """
CREATE TABLE IF NOT EXISTS vendors(vendor_id TEXT PRIMARY KEY, name TEXT, category TEXT, country TEXT,
  payment_terms TEXT, bank_account_token TEXT, bank_changed_on TEXT, onboarded_on TEXT, status TEXT,
  paid_before_window INTEGER, address TEXT, contact TEXT);
CREATE TABLE IF NOT EXISTS purchase_orders(po_number TEXT PRIMARY KEY, vendor_id TEXT, po_date TEXT,
  status TEXT, closed_on TEXT);
CREATE TABLE IF NOT EXISTS po_lines(po_number TEXT, line_no INTEGER, item TEXT, uom TEXT, qty REAL,
  unit_price REAL, PRIMARY KEY(po_number, line_no));
CREATE TABLE IF NOT EXISTS goods_receipts(receipt_id TEXT PRIMARY KEY, po_number TEXT, line_no INTEGER,
  received_qty REAL, received_date TEXT);
CREATE TABLE IF NOT EXISTS invoices(invoice_id TEXT PRIMARY KEY, seq INTEGER UNIQUE, vendor_id TEXT,
  vendor_name TEXT, invoice_number TEXT, invoice_number_norm TEXT, po_number TEXT, invoice_date TEXT,
  currency TEXT, subtotal REAL, tax REAL, total REAL, bank_token_mentioned TEXT, text_style TEXT,
  source TEXT, status TEXT, raw_text_hash TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS invoice_lines(invoice_id TEXT, line_no INTEGER, po_line_no INTEGER,
  description TEXT, qty REAL, unit_price REAL, line_total REAL, PRIMARY KEY(invoice_id, line_no));
CREATE TABLE IF NOT EXISTS invoice_labels(invoice_id TEXT PRIMARY KEY, split TEXT, error_type TEXT,
  true_route TEXT, is_fraud INTEGER, label_source TEXT, label_note TEXT);
CREATE TABLE IF NOT EXISTS invoice_texts(invoice_id TEXT PRIMARY KEY, text TEXT);
CREATE TABLE IF NOT EXISTS payments(payment_id INTEGER PRIMARY KEY AUTOINCREMENT,
  invoice_id TEXT NOT NULL UNIQUE, amount REAL NOT NULL, paid_at TEXT NOT NULL, method TEXT NOT NULL,
  approved_by TEXT);
CREATE TABLE IF NOT EXISTS review_queue(invoice_id TEXT PRIMARY KEY, route TEXT, reasons_json TEXT,
  status TEXT, created_at TEXT, resolved_at TEXT, reviewer TEXT, resolution_reason TEXT,
  explanation TEXT, draft_email TEXT);
CREATE TABLE IF NOT EXISTS audit_log(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, invoice_id TEXT,
  event TEXT, input_hash TEXT, route TEXT, outcome TEXT, reviewer_id TEXT, app_version TEXT, detail_json TEXT);
CREATE TABLE IF NOT EXISTS llm_calls(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, day TEXT, invoice_id TEXT,
  purpose TEXT, prompt_version TEXT, model TEXT, input_tokens INTEGER, output_tokens INTEGER, latency_ms REAL,
  cost_usd REAL, cache_hit INTEGER, status TEXT);
CREATE TABLE IF NOT EXISTS live_ids(n INTEGER PRIMARY KEY AUTOINCREMENT);
CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS audit_samples(week TEXT, invoice_id TEXT, verdict TEXT, reviewer TEXT, note TEXT,
  ts TEXT, PRIMARY KEY(week, invoice_id));
CREATE TABLE IF NOT EXISTS batch_runs(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, n INTEGER,
  false_approve_rate REAL, false_hold_rate REAL, confusion_json TEXT, mode TEXT);
CREATE INDEX IF NOT EXISTS ix_inv_vendor ON invoices(vendor_id, seq);
CREATE INDEX IF NOT EXISTS ix_inv_po ON invoices(po_number);
CREATE INDEX IF NOT EXISTS ix_inv_num ON invoices(vendor_id, invoice_number_norm);
CREATE INDEX IF NOT EXISTS ix_gr_po ON goods_receipts(po_number, line_no);
CREATE INDEX IF NOT EXISTS ix_il_inv ON invoice_lines(invoice_id);
CREATE TRIGGER IF NOT EXISTS audit_no_update BEFORE UPDATE ON audit_log
  BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
CREATE TRIGGER IF NOT EXISTS audit_no_delete BEFORE DELETE ON audit_log
  BEGIN SELECT RAISE(ABORT, 'audit_log is append-only'); END;
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    """Open (and create the schema of) the database. One connection per Streamlit rerun is fine."""
    conn = sqlite3.connect(str(path or config.db_path()), check_same_thread=False, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def _insert(conn: sqlite3.Connection, table: str, df: pd.DataFrame) -> None:
    df = df.astype(object).where(df.notna(), None)
    cols = list(df.columns)
    conn.executemany(f"INSERT OR REPLACE INTO {table}({','.join(cols)}) VALUES({','.join('?' * len(cols))})",
                     df.values.tolist())


def seed(conn: sqlite3.Connection) -> None:
    """Load vendors/POs/receipts/invoices from data/*.csv. Demo invoices are NOT loaded (see samples)."""
    d = config.DATA_DIR
    _insert(conn, "vendors", pd.read_csv(d / "vendors.csv", keep_default_na=False))
    _insert(conn, "purchase_orders", pd.read_csv(d / "purchase_orders.csv", keep_default_na=False))
    _insert(conn, "po_lines", pd.read_csv(d / "po_lines.csv"))
    _insert(conn, "goods_receipts", pd.read_csv(d / "goods_receipts.csv"))
    inv = pd.read_csv(d / "invoices.csv", keep_default_na=False)
    inv = inv[inv.split.isin(["train", "holdout"])].copy()
    inv["invoice_number_norm"] = inv.invoice_number.map(normalize_invoice_number)
    inv["source"] = "seed"
    inv["raw_text_hash"] = ""
    inv["created_at"] = inv.invoice_date
    inv["seq"] = inv.seq.astype(int)
    inv["bank_token_mentioned"] = inv.bank_token_mentioned.replace("", None)
    cols = ["invoice_id", "seq", "vendor_id", "vendor_name", "invoice_number", "invoice_number_norm", "po_number",
            "invoice_date", "currency", "subtotal", "tax", "total", "bank_token_mentioned", "text_style", "source",
            "status", "raw_text_hash", "created_at"]
    _insert(conn, "invoices", inv[cols])
    lab = inv[["invoice_id", "split", "error_type", "true_route", "is_fraud", "label_source", "label_note"]].copy()
    lab["is_fraud"] = lab.is_fraud.astype(str).str.lower().isin(["true", "1"]).astype(int)
    _insert(conn, "invoice_labels", lab)
    lines = pd.read_csv(d / "invoice_lines.csv")
    lines = lines[lines.invoice_id.isin(set(inv.invoice_id))]
    lines["po_line_no"] = lines.po_line_no.astype("Int64")
    _insert(conn, "invoice_lines", lines)
    conn.commit()


def ensure_seeded(path: str | Path | None = None) -> sqlite3.Connection:
    """Connect and seed if the database is empty (state is ephemeral on Streamlit Cloud)."""
    conn = connect(path)
    if conn.execute("SELECT COUNT(*) FROM vendors").fetchone()[0] == 0:
        seed(conn)
    return conn


_LLM_COLS = ("ts,day,invoice_id,purpose,prompt_version,model,input_tokens,output_tokens,latency_ms,cost_usd,"
             "cache_hit,status")


def reset_database(path: str | Path | None = None) -> sqlite3.Connection:
    """Delete the SQLite file and re-seed. Demo-only: this is the one place the audit log is wiped.

    The LLM call log survives the reset: it is what the daily LLM call cap counts, so wiping it
    would let anyone with the link reset the cap (and the spend it protects) with one button.
    """
    p = Path(path or config.db_path())
    kept: list[tuple] = []
    if p.exists():
        try:
            old = sqlite3.connect(p)
            kept = old.execute(f"SELECT {_LLM_COLS} FROM llm_calls ORDER BY id").fetchall()
            old.close()
        except sqlite3.Error:
            kept = []
        p.unlink()
    conn = ensure_seeded(p)
    if kept:
        conn.executemany(f"INSERT INTO llm_calls({_LLM_COLS}) VALUES({','.join('?' * 12)})", kept)
        conn.commit()
    return conn


# ------------------------------------------------------------------ settings
DEFAULTS = {
    "automation_enabled": "1" if config.AUTOMATION_ENABLED_DEFAULT else "0",
    "llm_daily_call_cap": str(config.LLM_DAILY_CALL_CAP),
    "daily_autopay_cap": str(config.DAILY_AUTOPAY_CAP),
    "per_invoice_autopay_cap": str(config.PER_INVOICE_AUTOPAY_CAP),
    "auto_approve_limit": str(config.AUTO_APPROVE_LIMIT),
}


def get_setting(conn: sqlite3.Connection, key: str) -> str:
    row = conn.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return row[0] if row else DEFAULTS[key]


def set_setting(conn: sqlite3.Connection, key: str, value: str | float | bool) -> None:
    if key not in DEFAULTS:
        raise KeyError(key)
    v = ("1" if value else "0") if isinstance(value, bool) else str(value)
    conn.execute("INSERT INTO settings(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                 (key, v))
    conn.commit()


def automation_enabled(conn: sqlite3.Connection) -> bool:
    return get_setting(conn, "automation_enabled") == "1"


def effective_params(conn: sqlite3.Connection) -> dict:
    """config thresholds, overlaid with the limits an operator changed on the Settings page."""
    p = config.rule_params()
    p["auto_approve_limit"] = float(get_setting(conn, "auto_approve_limit"))
    return p
