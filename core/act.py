"""Layer 4 - Act: the ONLY module that changes anything (payments, queue, invoice status).

It accepts a sealed Decision from decide.py and nothing else. Payment amounts are read from the
invoices table, never from the Decision. Every refusal is audit-logged with its reason.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field

from core import db, decide, guards, observe
from core.types import Decision, Reason


class ReviewError(ValueError):
    """A reviewer action was refused by a guard; the message lists why."""


@dataclass
class ActOutcome:
    outcome: str                      # PAID | QUEUED | REJECTED | REFUSED
    decision: Decision | None
    guard_events: list[guards.GuardEvent] = field(default_factory=list)
    payment_id: int | None = None


def _pay(conn: sqlite3.Connection, invoice_id: str, method: str, approver: str | None) -> int | None:
    amount = conn.execute("SELECT total FROM invoices WHERE invoice_id=?", (invoice_id,)).fetchone()[0]
    try:
        cur = conn.execute("INSERT INTO payments(invoice_id,amount,paid_at,method,approved_by) VALUES(?,?,?,?,?)",
                           (invoice_id, amount, db.now_iso(), method, approver))
    except sqlite3.IntegrityError:  # UNIQUE(invoice_id): guard 5 enforced by the database itself
        observe.log_event(conn, invoice_id, "GUARD_FIRED", outcome="IDEMPOTENCY", detail={"guard": "idempotency"})
        return None
    conn.execute("UPDATE invoices SET status='PAID' WHERE invoice_id=?", (invoice_id,))
    conn.commit()
    return cur.lastrowid


def _queue(conn: sqlite3.Connection, d: Decision, status: str) -> None:
    conn.execute("INSERT OR REPLACE INTO review_queue(invoice_id,route,reasons_json,status,created_at) VALUES(?,?,?,?,?)",
                 (d.invoice_id, d.route, json.dumps([r.to_dict() for r in d.reasons]), status, db.now_iso()))
    conn.execute("UPDATE invoices SET status=? WHERE invoice_id=?", ("REJECTED" if d.route == "REJECT" else "QUEUED", d.invoice_id))
    conn.commit()


def execute(conn: sqlite3.Connection, decision: object) -> ActOutcome:
    """Carry out a decision. Forged or altered decisions are refused (guard 9)."""
    if not decide.verify(decision):
        observe.log_event(conn, getattr(decision, "invoice_id", None), "GUARD_FIRED", outcome="FORGED_DECISION",
                          detail={"guard": "act_accepts_only_sealed_decisions"})
        return ActOutcome("REFUSED", None, [guards.GuardEvent("sealed_decision", "decision was not produced by decide.py", "")])
    d: Decision = decision  # type: ignore[assignment]
    if conn.execute("SELECT 1 FROM invoices WHERE invoice_id=?", (d.invoice_id,)).fetchone() is None:
        return ActOutcome("REFUSED", None, [guards.GuardEvent("unknown_invoice", d.invoice_id, "")])
    events: list[guards.GuardEvent] = []
    if d.route == "AUTO_APPROVE":
        events = guards.check_autopay(conn, d.invoice_id)
        for e in events:
            observe.log_event(conn, d.invoice_id, "GUARD_FIRED", outcome=e.guard, detail={"detail": e.detail})
        if not events:
            pid = _pay(conn, d.invoice_id, "AUTO", None)
            if pid:
                return ActOutcome("PAID", d, [], pid)
            events = [guards.GuardEvent("idempotency", "payment already exists", "DUPLICATE_INVOICE")]
        for e in events:
            d = decide.escalate(d, "HUMAN_REVIEW", Reason(e.reason_code or "KILL_SWITCH", f"[guard {e.guard}] {e.detail}", "guard"))
    _queue(conn, d, "AUTO_REJECTED" if d.route == "REJECT" else "OPEN")
    return ActOutcome("REJECTED" if d.route == "REJECT" else "QUEUED", d, events)


def reviewer_resolve(conn: sqlite3.Connection, invoice_id: str, action: str, reviewer: str, reason: str) -> dict:
    """Approve or reject a queued invoice. Approval passes through guards and is audit-logged."""
    if action not in ("APPROVE", "REJECT"):
        raise ReviewError("action must be APPROVE or REJECT")
    q = conn.execute("SELECT * FROM review_queue WHERE invoice_id=?", (invoice_id,)).fetchone()
    if q is None or q["status"] != "OPEN":
        raise ReviewError("invoice is not an open queue item")
    if len((reason or "").strip()) < 5 or not (reviewer or "").strip():
        observe.log_event(conn, invoice_id, "GUARD_FIRED", outcome="reason_required", reviewer=reviewer)
        raise ReviewError("a reviewer id and a typed reason (5+ characters) are mandatory")
    if action == "REJECT":
        conn.execute("UPDATE review_queue SET status='REJECTED', resolved_at=?, reviewer=?, resolution_reason=? WHERE invoice_id=?",
                     (db.now_iso(), reviewer, reason, invoice_id))
        conn.execute("UPDATE invoices SET status='REJECTED' WHERE invoice_id=?", (invoice_id,))
        conn.commit()
        observe.log_event(conn, invoice_id, "REVIEW_RESOLVED", route=q["route"], outcome="REJECTED", reviewer=reviewer,
                          detail={"reason": reason})
        return {"outcome": "REJECTED"}
    events = guards.check_reviewer_payment(conn, invoice_id, reviewer, reason)
    if events:
        for e in events:
            observe.log_event(conn, invoice_id, "GUARD_FIRED", outcome=e.guard, reviewer=reviewer, detail={"detail": e.detail})
        raise ReviewError("; ".join(e.detail for e in events))
    pid = _pay(conn, invoice_id, "REVIEWER", reviewer)
    if pid is None:
        raise ReviewError("a payment already exists for this invoice")
    conn.execute("UPDATE review_queue SET status='APPROVED', resolved_at=?, reviewer=?, resolution_reason=? WHERE invoice_id=?",
                 (db.now_iso(), reviewer, reason, invoice_id))
    conn.commit()
    observe.log_event(conn, invoice_id, "REVIEW_RESOLVED", route=q["route"], outcome="PAID", reviewer=reviewer,
                      detail={"reason": reason, "payment_id": pid})
    return {"outcome": "PAID", "payment_id": pid}
