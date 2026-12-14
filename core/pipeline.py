"""Orchestration of the six layers for one invoice: Trigger -> Data -> Decide -> Act (with Guard) -> Observe."""
from __future__ import annotations

import math

import sqlite3
from dataclasses import dataclass, field

from core import act, data_access as da, db, decide, explain, extract, guards, observe, trigger
from core.llm import LLMCapReached, LLMService, LLMUnavailable
from core.textutil import normalize_invoice_number, normalize_po
from core.types import Decision, Reason


@dataclass
class PipelineResult:
    status: str                                  # decided | input_rejected | llm_unavailable
    message: str = ""
    invoice_id: str | None = None
    inv: dict | None = None
    ctx: dict | None = None
    decision: Decision | None = None
    outcome: str | None = None                   # PAID | QUEUED | REJECTED
    guard_events: list = field(default_factory=list)
    explanation: dict | None = None
    extraction_calls: list = field(default_factory=list)
    raw_text: str | None = None


def persist_invoice(conn: sqlite3.Connection, inv: dict, ctx: dict | None, source: str, raw_hash: str) -> None:
    """Store the validated record (history for later invoices). Status is set by Act."""
    vid = ctx["vendor"]["vendor_id"] if ctx and ctx["vendor"] else None
    seq = ctx["seq"] if ctx else da.next_seq(conn)
    try:
        conn.execute("INSERT INTO invoices(invoice_id,seq,vendor_id,vendor_name,invoice_number,invoice_number_norm,po_number,"
                     "invoice_date,currency,subtotal,tax,total,bank_token_mentioned,text_style,source,status,raw_text_hash,created_at) "
                     "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (inv["invoice_id"], seq, vid, inv.get("vendor_name"), inv.get("invoice_number"),
                      normalize_invoice_number(inv.get("invoice_number")), inv.get("po_number"), inv.get("invoice_date") or db.today(),
                      inv.get("currency", "USD"), inv.get("subtotal"), inv.get("tax"), inv.get("total"),
                      inv.get("bank_token_mentioned"), source, source, "PENDING", raw_hash, db.now_iso()))
    except sqlite3.IntegrityError:  # another session took this seq: take the next one
        conn.execute("INSERT INTO invoices(invoice_id,seq,vendor_id,vendor_name,invoice_number,invoice_number_norm,po_number,"
                     "invoice_date,currency,subtotal,tax,total,bank_token_mentioned,text_style,source,status,raw_text_hash,created_at) "
                     "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (inv["invoice_id"], da.next_seq(conn), vid, inv.get("vendor_name"), inv.get("invoice_number"),
                      normalize_invoice_number(inv.get("invoice_number")), inv.get("po_number"), inv.get("invoice_date") or db.today(),
                      inv.get("currency", "USD"), inv.get("subtotal"), inv.get("tax"), inv.get("total"),
                      inv.get("bank_token_mentioned"), source, source, "PENDING", raw_hash, db.now_iso()))
    for i, ln in enumerate(inv.get("lines", [])):
        po_line = ctx["line_map"][i] if ctx else None
        conn.execute("INSERT INTO invoice_lines(invoice_id,line_no,po_line_no,description,qty,unit_price,line_total) VALUES(?,?,?,?,?,?,?)",
                     (inv["invoice_id"], i + 1, po_line, ln["description"], ln["qty"], ln["unit_price"], ln["line_total"]))
    conn.commit()


def _log_decision(conn: sqlite3.Connection, d: Decision, input_hash: str) -> None:
    observe.log_event(conn, d.invoice_id, "DECISION", input_hash=input_hash, route=d.route, detail={
        "rules": [r.to_dict() for r in d.rule_results], "model_score": d.model_score,
        "model_top_reasons": d.model_top_reasons, "trace": d.trace, "reasons": [r.to_dict() for r in d.reasons]})


def _finish(conn: sqlite3.Connection, svc: LLMService, res: PipelineResult, decision: Decision, source: str,
            input_hash: str, ctx: dict | None, raw_text: str | None) -> PipelineResult:
    inv = res.inv
    _log_decision(conn, decision, input_hash)
    persist_invoice(conn, inv, ctx, source, input_hash)
    if raw_text:
        conn.execute("INSERT OR REPLACE INTO invoice_texts(invoice_id,text) VALUES(?,?)", (inv["invoice_id"], raw_text))
        conn.commit()
    out = act.execute(conn, decision)
    final = out.decision or decision
    observe.log_event(conn, inv["invoice_id"], "OUTCOME", input_hash=input_hash, route=final.route, outcome=out.outcome,
                      detail={"guards": [{"guard": e.guard, "detail": e.detail} for e in out.guard_events],
                              "payment_id": out.payment_id})
    res.decision, res.outcome, res.guard_events, res.status = final, out.outcome, out.guard_events, "decided"
    if final.route != "AUTO_APPROVE" and out.outcome != "REFUSED":
        res.explanation = explain.explain(svc, final, inv)  # display-only; cannot change the route
        conn.execute("UPDATE review_queue SET explanation=?, draft_email=? WHERE invoice_id=?",
                     (res.explanation["summary"], res.explanation["vendor_email"], inv["invoice_id"]))
        conn.commit()
    return res


def _failed(conn, svc, raw_text, invoice_id, input_hash, code, detail, hits) -> PipelineResult:
    inv = {"invoice_id": invoice_id, "vendor_name": "(not extracted)", "invoice_number": "", "po_number": None,
           "invoice_date": None, "currency": "USD", "lines": [], "subtotal": 0.0, "tax": 0.0, "total": 0.0,
           "bank_token_mentioned": None, "signals": {"injection_hits": hits}, "source": "text"}
    extra = [Reason("INJECTION_PATTERN", "Pattern(s): " + ", ".join(hits), "rule")] if hits else []
    d = decide.failed_extraction(invoice_id, code, detail, extra)
    res = PipelineResult("decided", invoice_id=invoice_id, inv=inv, raw_text=raw_text)
    return _finish(conn, svc, res, d, "text", input_hash, None, raw_text)


def process_text(conn: sqlite3.Connection, svc: LLMService, raw_text: str, model=None, filename: str | None = None) -> PipelineResult:
    """Text path: bound -> scan -> LLM extract -> code validates -> rules/ML -> Act."""
    try:
        clean = trigger.sanitize_text(raw_text)
    except trigger.InputRejected as exc:
        observe.log_event(conn, None, "INPUT_REJECTED", outcome="REJECTED_AT_INTAKE", detail={"reason": str(exc), "file": filename})
        return PipelineResult("input_rejected", str(exc))
    h = observe.sha(clean)
    hits = trigger.injection_scan(clean)
    invoice_id = da.next_live_id(conn)
    observe.log_event(conn, invoice_id, "INPUT_ACCEPTED", input_hash=h, detail={"chars": len(clean), "injection_hits": hits, "file": filename})
    try:
        outcome = extract.extract_invoice(svc, clean, invoice_id)
    except LLMCapReached as exc:
        return _failed(conn, svc, clean, invoice_id, h, "LLM_CAP_REACHED", str(exc), hits)
    except LLMUnavailable as exc:
        observe.log_event(conn, invoice_id, "LLM_UNAVAILABLE", input_hash=h, detail={"reason": str(exc)})
        return PipelineResult("llm_unavailable", f"Live LLM unavailable; use a sample or the structured form. Reason: {exc}", invoice_id=invoice_id, raw_text=clean)
    if not outcome.ok:
        r = _failed(conn, svc, clean, invoice_id, h, "EXTRACTION_FAILED", outcome.error or "extraction failed", hits)
        r.extraction_calls = outcome.calls
        return r
    inv = extract.to_invoice(outcome.extraction, clean, invoice_id)
    params = db.effective_params(conn)
    ctx = da.build_context(conn, inv, params)
    observe.log_event(conn, invoice_id, "EXTRACTION", input_hash=h, detail={
        "confidence": inv["signals"]["extraction_confidence"], "llm_suspicious": inv["signals"]["llm_suspicious"],
        "recomputed": inv["recomputed"], "attempts": outcome.attempts,
        "retry_reason": outcome.retry_reason})
    res = PipelineResult("decided", invoice_id=invoice_id, inv=inv, ctx=ctx, extraction_calls=outcome.calls, raw_text=clean)
    return _finish(conn, svc, res, decide.decide(invoice_id, inv, ctx, params, model), "text", h, ctx, clean)


def process_structured(conn: sqlite3.Connection, svc: LLMService, fields: dict, model=None) -> PipelineResult:
    """Structured-form path: zero extraction LLM calls (the explain call is optional and falls back to a template)."""
    invoice_id = da.next_live_id(conn)
    missing: list[str] = []

    def num(v, name: str) -> float:
        """A blank, NaN or non-numeric form cell is recorded as missing (never a crash, never a silent number)."""
        try:
            f = float(v)
        except (TypeError, ValueError):
            f = math.nan
        if math.isnan(f):
            missing.append(name)
            return 0.0
        return f

    lines = [{"description": str(l["description"]), "qty": num(l.get("qty"), f"line {i} qty"),
              "unit_price": num(l.get("unit_price"), f"line {i} unit_price"),
              "line_total": num(l.get("line_total"), f"line {i} line_total")}
             for i, l in enumerate(fields.get("lines", []), start=1)]
    inv = {"invoice_id": invoice_id, "vendor_name": (fields.get("vendor_name") or "").strip(),
           "invoice_number": (fields.get("invoice_number") or "").strip(), "po_number": normalize_po(fields.get("po_number")),
           "invoice_date": fields.get("invoice_date"), "currency": fields.get("currency") or "USD", "lines": lines,
           "subtotal": num(fields.get("subtotal"), "subtotal"), "tax": num(fields.get("tax"), "tax"), "total": num(fields.get("total"), "total"),
           "missing_extracted": missing,
           "bank_token_mentioned": fields.get("bank_token_mentioned") or None,
           "bank_tokens_seen": [fields["bank_token_mentioned"]] if fields.get("bank_token_mentioned") else [],
           "signals": {"injection_hits": trigger.scan_structured(fields), "llm_suspicious": False, "extraction_confidence": None},
           "source": "form"}
    h = observe.sha(repr(sorted((k, str(v)) for k, v in fields.items())))
    params = db.effective_params(conn)
    ctx = da.build_context(conn, inv, params)
    observe.log_event(conn, invoice_id, "INPUT_ACCEPTED", input_hash=h, detail={"path": "structured_form", "llm_extraction": False})
    res = PipelineResult("decided", invoice_id=invoice_id, inv=inv, ctx=ctx)
    return _finish(conn, svc, res, decide.decide(invoice_id, inv, ctx, params, model), "form", h, ctx, None)


def evaluate_stored(conn: sqlite3.Connection, invoice_id: str, model=None, params: dict | None = None) -> Decision:
    """Decide a SEEDED invoice (as of its own seq) without persisting or paying anything (batch/eval)."""
    params = params or db.effective_params(conn)
    inv = da.invoice_record(conn, invoice_id)
    t = da.seed_text(invoice_id)
    inv["signals"]["injection_hits"] = trigger.injection_scan(t["text"]) if t else []
    ctx = da.build_context(conn, inv, params, seq=inv["seq"])
    return decide.decide(invoice_id, inv, ctx, params, model)


def evaluate_stored_via_llm(conn: sqlite3.Connection, svc: LLMService, invoice_id: str, model=None, params: dict | None = None):
    """Like evaluate_stored, but the fields come from (cached) LLM extraction of the invoice text.

    Returns (Decision, ExtractionOutcome | None). Nothing is persisted or paid. Raises LLMUnavailable on a cache miss.
    """
    params = params or db.effective_params(conn)
    seed = da.invoice_record(conn, invoice_id)
    t = da.seed_text(invoice_id)
    clean = trigger.sanitize_text(t["text"])
    hits = trigger.injection_scan(clean)
    try:
        out = extract.extract_invoice(svc, clean, invoice_id)
    except LLMCapReached:
        return decide.failed_extraction(invoice_id, "LLM_CAP_REACHED", "cap"), None
    if not out.ok:
        extra = [Reason("INJECTION_PATTERN", "scan", "rule")] if hits else []
        return decide.failed_extraction(invoice_id, "EXTRACTION_FAILED", out.error or "", extra), out
    inv = extract.to_invoice(out.extraction, clean, invoice_id)
    ctx = da.build_context(conn, inv, params, seq=seed["seq"])
    return decide.decide(invoice_id, inv, ctx, params, model), out
