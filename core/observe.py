"""Layer 6 - Observe: append-only audit log, LLM call log, metrics, audit sample, stop threshold."""
from __future__ import annotations

import hashlib
import json
import random
import sqlite3
from datetime import date, datetime, timezone

import config
from core import db


def sha(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def log_event(conn: sqlite3.Connection, invoice_id: str | None, event: str, *, input_hash: str | None = None,
              route: str | None = None, outcome: str | None = None, reviewer: str | None = None,
              detail: dict | None = None) -> None:
    """Append one row to audit_log. There is no update/delete code path (and SQL triggers forbid it)."""
    conn.execute("INSERT INTO audit_log(ts,invoice_id,event,input_hash,route,outcome,reviewer_id,app_version,detail_json) "
                 "VALUES(?,?,?,?,?,?,?,?,?)",
                 (db.now_iso(), invoice_id, event, input_hash, route, outcome, reviewer, config.APP_VERSION,
                  json.dumps(detail or {}, default=str)))
    conn.commit()


def log_llm_call(conn: sqlite3.Connection, invoice_id: str | None, purpose: str, prompt_version: str, model: str,
                 in_tok: int, out_tok: int, latency_ms: float, cost: float, cache_hit: bool, status: str) -> None:
    conn.execute("INSERT INTO llm_calls(ts,day,invoice_id,purpose,prompt_version,model,input_tokens,output_tokens,"
                 "latency_ms,cost_usd,cache_hit,status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                 (db.now_iso(), db.today(), invoice_id, purpose, prompt_version, model, in_tok, out_tok,
                  latency_ms, cost, int(cache_hit), status))
    log_event(conn, invoice_id, "LLM_CALL", outcome=status, detail={
        "purpose": purpose, "prompt_version": prompt_version, "model": model, "input_tokens": in_tok,
        "output_tokens": out_tok, "latency_ms": round(latency_ms, 1), "cost_usd": round(cost, 6),
        "source": "cache" if cache_hit else "live"})


def llm_calls_today(conn: sqlite3.Connection) -> int:
    return conn.execute("SELECT COUNT(*) FROM llm_calls WHERE day=? AND status IN ('ok','invalid')", (db.today(),)).fetchone()[0]


def llm_spend_today(conn: sqlite3.Connection) -> float:
    return conn.execute("SELECT COALESCE(SUM(cost_usd),0) FROM llm_calls WHERE day=?", (db.today(),)).fetchone()[0]


# ------------------------------------------------------------------ metrics
def live_metrics(conn: sqlite3.Connection) -> dict:
    """Operational metrics over invoices processed by the running app (source != seed)."""
    rows = conn.execute("SELECT status, COUNT(*) n FROM invoices WHERE source!='seed' GROUP BY status").fetchall()
    by = {r["status"]: r["n"] for r in rows}
    total = sum(by.values())
    q = conn.execute("SELECT created_at FROM review_queue WHERE status='OPEN'").fetchall()
    ages = [(datetime.now(timezone.utc) - datetime.strptime(r[0], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)).total_seconds() / 3600 for r in q]
    routes = {r["route"]: r["n"] for r in conn.execute(
        "SELECT route, COUNT(*) n FROM audit_log WHERE event='DECISION' GROUP BY route")}
    n_dec = sum(routes.values())
    return {"processed": total, "paid": by.get("PAID", 0), "queued_open": len(q),
            "auto_approve_rate": routes.get("AUTO_APPROVE", 0) / n_dec if n_dec else None,
            "hold_rate": routes.get("HOLD", 0) / n_dec if n_dec else None,
            "routes": routes, "oldest_queue_age_h": max(ages) if ages else 0.0,
            "avg_queue_age_h": sum(ages) / len(ages) if ages else 0.0,
            "llm_calls_today": llm_calls_today(conn), "llm_spend_today": llm_spend_today(conn)}


# --------------------------------------------------------- weekly audit sample
def iso_week(d: date | None = None) -> str:
    d = d or date.today()
    y, w, _ = d.isocalendar()
    return f"{y}-W{w:02d}"


def audit_sample(conn: sqlite3.Connection, week: str | None = None, n: int | None = None) -> list[dict]:
    """A reproducible random sample of auto-approved (PAID by AUTO) invoices for human spot-check."""
    week, n = week or iso_week(), n or config.AUDIT_SAMPLE_SIZE
    existing = conn.execute("SELECT invoice_id FROM audit_samples WHERE week=?", (week,)).fetchall()
    if not existing:
        ids = [r[0] for r in conn.execute(
            "SELECT p.invoice_id FROM payments p WHERE p.method='AUTO' ORDER BY p.invoice_id")]
        random.Random(f"{config.SEED}-{week}").shuffle(ids)
        for i in ids[:n]:
            conn.execute("INSERT OR IGNORE INTO audit_samples(week,invoice_id,verdict,reviewer,note,ts) VALUES(?,?,NULL,NULL,NULL,?)",
                         (week, i, db.now_iso()))
        conn.commit()
    return [dict(r) for r in conn.execute("SELECT * FROM audit_samples WHERE week=? ORDER BY invoice_id", (week,))]


def record_audit_verdict(conn: sqlite3.Connection, week: str, invoice_id: str, verdict: str, reviewer: str, note: str) -> dict:
    """verdict in {'OK','SHOULD_NOT_HAVE_BEEN_APPROVED'}; then evaluate the stop threshold."""
    if verdict not in ("OK", "SHOULD_NOT_HAVE_BEEN_APPROVED"):
        raise ValueError("bad verdict")
    conn.execute("UPDATE audit_samples SET verdict=?, reviewer=?, note=?, ts=? WHERE week=? AND invoice_id=?",
                 (verdict, reviewer, note, db.now_iso(), week, invoice_id))
    conn.commit()
    log_event(conn, invoice_id, "AUDIT_SAMPLE_VERDICT", outcome=verdict, reviewer=reviewer, detail={"week": week, "note": note})
    return check_stop_threshold(conn, week=week)


def audit_false_approve_rate(conn: sqlite3.Connection, week: str | None = None) -> tuple[float | None, int]:
    """False-approve rate within one week's audit sample (default: this ISO week), so old weeks cannot dilute it."""
    rows = conn.execute("SELECT verdict FROM audit_samples WHERE verdict IS NOT NULL AND week=?",
                        (week or iso_week(),)).fetchall()
    if not rows:
        return None, 0
    bad = sum(1 for r in rows if r[0] == "SHOULD_NOT_HAVE_BEEN_APPROVED")
    return bad / len(rows), len(rows)


def check_stop_threshold(conn: sqlite3.Connection, rate: float | None = None, n: int | None = None, source: str = "audit sample",
                         week: str | None = None) -> dict:
    """If the measured false-approve rate breaches the stop threshold, switch automation OFF and log it."""
    if rate is None:
        rate, n = audit_false_approve_rate(conn, week)
    thr = config.STOP_THRESHOLD_FALSE_APPROVE_RATE
    breached = rate is not None and (n or 0) >= config.AUDIT_MIN_REVIEWED_FOR_STOP and rate > thr
    if breached and db.automation_enabled(conn):
        db.set_setting(conn, "automation_enabled", False)
        log_event(conn, None, "STOP_THRESHOLD_BREACH", outcome="AUTOMATION_OFF",
                  detail={"source": source, "rate": rate, "n": n, "threshold": thr})
    return {"rate": rate, "n": n, "threshold": thr, "breached": bool(breached)}
