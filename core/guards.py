"""Layer 5 - Guard: hard limits in code. None of these can be argued with by a score or a prompt.

check_autopay re-derives its facts from the DATABASE (not from the Decision object), so even a
correct-looking AUTO_APPROVE decision is stopped if the vendor is new, the bank changed, a cap is hit,
or automation is off. Every fired guard is written to the audit log by the caller (act.py / llm.py).
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass

from core import data_access as da
from core import db, observe
from core import rules as rules_mod
from core.types import SEVERITY


class RouteLoosened(AssertionError):
    """Guard 6: a stage tried to make the route less strict."""


@dataclass
class GuardEvent:
    guard: str
    detail: str
    reason_code: str  # reason code recorded on the decision


def assert_monotonic(before: str, after: str) -> str:
    """Guard 6. The route may only stay or get stricter after the rules; anything else is a bug."""
    if SEVERITY[after] < SEVERITY[before]:
        raise RouteLoosened(f"route loosened {before} -> {after}")
    return after


def llm_calls_remaining(conn: sqlite3.Connection) -> int:
    """Guard 7 (read side): how many LLM requests are left today."""
    return int(db.get_setting(conn, "llm_daily_call_cap")) - observe.llm_calls_today(conn)


def _facts(conn: sqlite3.Connection, invoice_id: str) -> tuple[dict, dict, dict]:
    inv = da.invoice_record(conn, invoice_id)
    params = db.effective_params(conn)
    ctx = da.build_context(conn, inv, params, seq=inv["seq"])
    return inv, ctx, params


def check_autopay(conn: sqlite3.Connection, invoice_id: str) -> list[GuardEvent]:
    """Guards 1-5 before an AUTO payment. Returns the guards that fired (empty = may pay)."""
    ev: list[GuardEvent] = []
    inv, ctx, params = _facts(conn, invoice_id)
    amount = float(inv["total"] or 0)
    if not db.automation_enabled(conn):
        ev.append(GuardEvent("kill_switch", "automation_enabled is OFF: nothing is paid, everything queues", "KILL_SWITCH"))
    if amount <= 0:
        ev.append(GuardEvent("invalid_amount", f"amount {amount} is not payable", "MISSING_FIELDS"))
    cap = float(db.get_setting(conn, "per_invoice_autopay_cap"))
    if amount > cap:
        ev.append(GuardEvent("per_invoice_cap", f"${amount:,.2f} > per-invoice auto-pay cap ${cap:,.0f}", "OVER_APPROVAL_LIMIT"))
    paid_today = conn.execute("SELECT COALESCE(SUM(amount),0) FROM payments WHERE method='AUTO' AND substr(paid_at,1,10)=?",
                              (db.today(),)).fetchone()[0]
    dcap = float(db.get_setting(conn, "daily_autopay_cap"))
    if paid_today + amount > dcap:
        ev.append(GuardEvent("daily_cap", f"${paid_today:,.2f} paid today + ${amount:,.2f} > daily cap ${dcap:,.0f}", "OVER_APPROVAL_LIMIT"))
    ok, code, detail = rules_mod.rule_new_vendor(inv, ctx, params)
    if not ok:
        ev.append(GuardEvent("never_autopay_new_vendor", detail, code))
    ok, code, detail = rules_mod.rule_bank_change(inv, ctx, params)
    if not ok:
        ev.append(GuardEvent("never_autopay_bank_change", detail, code))
    if conn.execute("SELECT 1 FROM payments WHERE invoice_id=?", (invoice_id,)).fetchone():
        ev.append(GuardEvent("idempotency", "a payment already exists for this invoice", "DUPLICATE_INVOICE"))
    return ev


def check_reviewer_payment(conn: sqlite3.Connection, invoice_id: str, reviewer: str, reason: str) -> list[GuardEvent]:
    """Guards for a human approval: mandatory reason, kill switch, idempotency, payable amount."""
    ev: list[GuardEvent] = []
    if not (reviewer or "").strip():
        ev.append(GuardEvent("reviewer_required", "a reviewer id is required", "MISSING_FIELDS"))
    if len((reason or "").strip()) < 5:
        ev.append(GuardEvent("reason_required", "a typed reason of at least 5 characters is required", "MISSING_FIELDS"))
    if not db.automation_enabled(conn):
        ev.append(GuardEvent("kill_switch", "automation is OFF: no payments are released until it is switched on", "KILL_SWITCH"))
    row = conn.execute("SELECT total FROM invoices WHERE invoice_id=?", (invoice_id,)).fetchone()
    nlines = conn.execute("SELECT COUNT(*) FROM invoice_lines WHERE invoice_id=?", (invoice_id,)).fetchone()[0]
    if row is None or not row["total"] or row["total"] <= 0 or nlines == 0:
        ev.append(GuardEvent("no_payable_amount", "no extracted amount/lines: resubmit via the structured form", "EXTRACTION_FAILED"))
    if conn.execute("SELECT 1 FROM payments WHERE invoice_id=?", (invoice_id,)).fetchone():
        ev.append(GuardEvent("idempotency", "a payment already exists for this invoice", "DUPLICATE_INVOICE"))
    return ev
