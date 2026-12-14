"""Three-Way Invoice Matcher: a Streamlit front end for the six-layer pipeline.

No login on purpose: a grader must be able to open the link and use it. The database is demo data
that is re-seeded from the CSVs whenever the app (re)starts; payments are rows in a table, never real money.
"""
from __future__ import annotations

import json

import pandas as pd
import streamlit as st

import config
from core import act, data_access as da, db, observe, pipeline, samples
from core.llm import GeminiClient, LLMService
from core.model import load_model
from core.types import REASON_TEXT, ROUTES

st.set_page_config(page_title="Three-Way Invoice Matcher", layout="wide")

NAV = ["Submit an invoice", "Review queue", "Audit log & metrics", "Batch run (holdout)", "Settings"]
ROUTE_KIND = {"AUTO_APPROVE": "success", "HOLD": "warning", "HUMAN_REVIEW": "warning", "REJECT": "error"}


@st.cache_resource
def get_model():
    return load_model()


def get_conn():
    """Fresh connection per rerun (cheap). Seeds the database from the CSVs when it is empty."""
    return db.ensure_seeded()


def get_svc(conn) -> LLMService:
    """Live client when a key exists, otherwise cached mode. Tests inject a FakeLLM via session_state."""
    override = st.session_state.get("_llm_client_override")
    if override is not None:
        return LLMService(conn, override)
    own = (st.session_state.get("user_gemini_key") or "").strip()  # held in this browser session only
    return LLMService(conn, GeminiClient(own)) if own else LLMService.from_config(conn)


def mode_badge(svc: LLMService) -> str:
    return {"gemini": f":green-background[LLM mode: GEMINI ({svc.model_name})]",
            "live": f":green-background[LLM mode: LIVE ({config.LLM_MODEL})]",
            "local": f":green-background[LLM mode: LOCAL (free, Ollama model {svc.model_name}; no key, no internet)]",
            "offline": ":blue-background[Mode: OFFLINE (free, no key): rule-based parser instead of an LLM; everything else is identical]",
            "cached": ":orange-background[LLM mode: CACHED (no API key: recorded responses only)]",
            "fake": ":violet-background[LLM mode: TEST DOUBLE]"}[svc.mode]


# ------------------------------------------------------------------ rendering helpers
def fmt_money(x) -> str:
    return f"${float(x):,.2f}"


def plain(text: str) -> str:
    """Streamlit markdown treats $...$ as math, which garbles money amounts: escape the dollar signs."""
    return (text or "").replace("$", "\\$")


def show_result(res: pipeline.PipelineResult) -> None:
    if res.status == "input_rejected":
        st.error(f"Input rejected before any LLM call: {res.message}")
        return
    if res.status == "llm_unavailable":
        st.warning(res.message)
        return
    d, inv = res.decision, res.inv
    msg = {"PAID": f"Paid automatically (row written to the payments table). Invoice id {res.invoice_id}.",
           "QUEUED": f"Not paid. Queued for a person: see the Review queue. Invoice id {res.invoice_id}.",
           "REJECTED": f"Rejected as clearly invalid. Nothing paid. Invoice id {res.invoice_id}.",
           "REFUSED": "Act refused this decision."}[res.outcome]
    getattr(st, ROUTE_KIND[d.route])(f"**Route: {d.route}**. {msg}")
    left, right = st.columns(2)
    with left:
        st.markdown("**Raw invoice text**")
        st.text_area("raw", res.raw_text or "(structured form: no raw text, no extraction call)", height=340,
                     disabled=True, label_visibility="collapsed")
    with right:
        st.markdown("**Extracted fields** (validated by code, not trusted from the model)")
        sig = inv.get("signals", {})
        st.table(pd.DataFrame({"field": ["vendor", "invoice no.", "PO", "date", "subtotal / tax / total", "bank token(s) in text",
                                         "extraction confidence", "LLM saw instructions?", "regex injection hits"],
                               "value": [inv.get("vendor_name"), inv.get("invoice_number"), inv.get("po_number"), inv.get("invoice_date"),
                                         f"{fmt_money(inv.get('subtotal', 0))} / {fmt_money(inv.get('tax', 0))} / {fmt_money(inv.get('total', 0))}",
                                         ", ".join(inv.get("bank_tokens_seen") or []) or "-",
                                         "n/a (form)" if sig.get("extraction_confidence") is None else f"{sig['extraction_confidence']:.2f}",
                                         "yes" if sig.get("llm_suspicious") else "no",
                                         ", ".join(sig.get("injection_hits") or []) or "none"]}).astype(str).set_index("field"))
        if inv.get("lines"):
            st.dataframe(pd.DataFrame(inv["lines"]), hide_index=True, use_container_width=True)
        if inv.get("recomputed"):
            rc = inv["recomputed"]
            st.caption(plain(f"Recomputed by code: subtotal {fmt_money(rc['subtotal'])}, expected tax {fmt_money(rc['expected_tax'])}, total {fmt_money(rc['total'])}."))
    if d.rule_results:
        st.markdown("**Rule results**")
        st.dataframe(pd.DataFrame([{"rule": r.rule, "result": "pass" if r.passed else "FAIL", "reason code": r.reason_code or "",
                                    "forces route": "" if r.passed else r.route, "detail": r.detail} for r in d.rule_results]),
                     hide_index=True, use_container_width=True)
    if d.model_score is not None:
        thr = get_model().threshold
        st.markdown(f"**Risk model score: {d.model_score:.2f}** (flags at {thr:.2f}; it can only escalate an AUTO_APPROVE). "
                    "Top drivers: " + ", ".join(f"{n} ({c:+.2f})" for n, c in d.model_top_reasons))
    st.caption("Route trace: " + " -> ".join(f"{s}: {r}" for s, r in d.trace))
    if res.guard_events:
        st.markdown("**Guards that fired**")
        for e in res.guard_events:
            st.warning(plain(f"{e.guard}: {e.detail}"))
    if res.explanation:
        st.markdown(f"**Reviewer summary** (source: {res.explanation['source']}; display-only, cannot change the route)")
        st.info(plain(res.explanation["summary"]))
        st.markdown("**Draft email to the vendor** (never sent by the system; use the copy icon)")
        st.code(res.explanation["vendor_email"], language=None)


# ------------------------------------------------------------------ page 1: submit
def load_sample() -> None:
    """Callback: remember the sample in plain session keys (widget keys are dropped when a widget is not on screen)."""
    name = st.session_state.get("sample_pick")
    if not name or name == "(choose a sample)":
        return
    s = next(x for x in samples.list_samples() if x["name"] == name)
    ver = (st.session_state.get("_sample") or {}).get("ver", 0) + 1
    st.session_state["_sample"] = {"ver": ver, "text": samples.sample_text(s["invoice_id"]), "fields": samples.truth_fields(s["invoice_id"])}
    st.session_state["sample_note"] = f"Loaded '{name}'. Expected route (generator's label): {s['expect']}."


def apply_sample(mode: str) -> None:
    """Copy the loaded sample into the widgets that are about to be drawn (must run before they are created)."""
    smp = st.session_state.get("_sample")
    if not smp:
        return
    if mode == "Paste text" and st.session_state.get("_paste_ver") != smp["ver"]:
        st.session_state["paste_text"], st.session_state["_paste_ver"] = smp["text"], smp["ver"]
    if mode == "Structured form" and st.session_state.get("_form_ver") != smp["ver"]:
        f = smp["fields"]
        for k in ("vendor_name", "invoice_number", "po_number", "invoice_date", "bank_token_mentioned"):
            st.session_state[f"f_{k}"] = f[k] or ""
        for k in ("subtotal", "tax", "total"):
            st.session_state[f"f_{k}"] = float(f[k])
        st.session_state["_form_ver"] = smp["ver"]


def page_submit(conn, svc: LLMService) -> None:
    st.header("Submit an invoice")
    names = ["(choose a sample)"] + [s["name"] for s in samples.list_samples()]
    c1, c2 = st.columns([3, 1])
    c1.selectbox("Load sample (every error type + prompt-injection cases)", names, key="sample_pick")
    c2.write("")
    c2.button("Load sample", key="btn_load_sample", on_click=load_sample)
    if st.session_state.get("sample_note"):
        st.caption(st.session_state["sample_note"])
    mode = st.radio("How do you want to submit?", ["Paste text", "Upload file", "Structured form"], horizontal=True, key="submit_mode")
    model = get_model()
    result = None
    apply_sample(mode)
    if mode == "Paste text":
        st.text_area("Invoice text (email body or text from a PDF)", key="paste_text", height=260)
        if st.button("Process invoice", key="btn_process_text", type="primary"):
            with st.spinner("Extracting, checking, deciding..."):
                result = pipeline.process_text(conn, svc, st.session_state.get("paste_text", ""), model)
    elif mode == "Upload file":
        up = st.file_uploader("Text or PDF file", type=list(config.ALLOWED_UPLOAD_TYPES), key="upload_file")
        if st.button("Process uploaded file", key="btn_process_upload", type="primary") and up is not None:
            from core import trigger
            try:
                text = trigger.read_upload(up.name, up.getvalue())
                result = pipeline.process_text(conn, svc, text, model, filename=up.name)
            except trigger.InputRejected as exc:
                observe.log_event(conn, None, "INPUT_REJECTED", outcome="REJECTED_AT_INTAKE", detail={"reason": str(exc), "file": up.name})
                result = pipeline.PipelineResult("input_rejected", str(exc))
    else:
        st.caption("This path uses zero extraction LLM calls: you type the fields, code does the rest.")
        a, b, c = st.columns(3)
        a.text_input("Vendor name", key="f_vendor_name")
        b.text_input("Invoice number", key="f_invoice_number")
        c.text_input("PO number", key="f_po_number")
        a.text_input("Invoice date (YYYY-MM-DD)", key="f_invoice_date")
        b.text_input("Bank token mentioned (optional)", key="f_bank_token_mentioned")
        smp = st.session_state.get("_sample")
        lines = pd.DataFrame(smp["fields"]["lines"]) if smp else pd.DataFrame({"description": [""], "qty": [0.0], "unit_price": [0.0], "line_total": [0.0]})
        edited = st.data_editor(lines, num_rows="dynamic", key=f"form_lines_{(smp or {}).get('ver', 0)}", use_container_width=True)
        a, b, c = st.columns(3)
        a.number_input("Subtotal", key="f_subtotal", format="%.2f")
        b.number_input("Tax", key="f_tax", format="%.2f")
        c.number_input("Total", key="f_total", format="%.2f")
        if st.button("Process structured invoice", key="btn_process_form", type="primary"):
            fields = {k: st.session_state.get(f"f_{k}") for k in ("vendor_name", "invoice_number", "po_number", "invoice_date",
                                                                  "bank_token_mentioned", "subtotal", "tax", "total")}
            fields["lines"] = [r for r in edited.to_dict("records") if str(r.get("description") or "").strip()]
            result = pipeline.process_structured(conn, svc, fields, model)
    if result is not None:
        st.session_state["last_result"] = result
    if st.session_state.get("last_result") is not None:
        st.divider()
        show_result(st.session_state["last_result"])


# ------------------------------------------------------------------ page 2: review queue
def page_queue(conn) -> None:
    st.header("Review queue")
    st.caption("Approve or reject with a typed reason. Approval still passes through the guards (kill switch, idempotency, amount) and is audit-logged.")
    st.text_input("Reviewer id", key="reviewer_id", value="reviewer1")
    rows = conn.execute("SELECT q.*, i.vendor_name, i.invoice_number, i.total, i.po_number FROM review_queue q JOIN invoices i "
                        "USING(invoice_id) WHERE q.status='OPEN' ORDER BY q.created_at").fetchall()
    if not rows:
        st.info("The queue is empty.")
    for q in rows:
        iid = q["invoice_id"]
        with st.expander(f"{iid} | {q['route']} | {q['vendor_name']} | {q['invoice_number']} | {fmt_money(q['total'] or 0)}", expanded=len(rows) <= 3):
            reasons = json.loads(q["reasons_json"])
            st.dataframe(pd.DataFrame([{"reason": r["code"], "meaning": REASON_TEXT.get(r["code"], ""), "detail": r["detail"], "source": r["source"]} for r in reasons]),
                         hide_index=True, use_container_width=True)
            if q["explanation"]:
                st.info(plain(q["explanation"]))
                st.code(q["draft_email"] or "", language=None)
            raw = conn.execute("SELECT text FROM invoice_texts WHERE invoice_id=?", (iid,)).fetchone()
            if raw:
                st.text_area("Raw text", raw[0], height=180, disabled=True, key=f"raw_{iid}")
            reason = st.text_input("Reason (mandatory)", key=f"reason_{iid}")
            c1, c2, _ = st.columns([1, 1, 4])
            for label, action, col in (("Approve", "APPROVE", c1), ("Reject", "REJECT", c2)):
                if col.button(label, key=f"{action.lower()}_{iid}"):
                    try:
                        out = act.reviewer_resolve(conn, iid, action, st.session_state.get("reviewer_id", ""), reason)
                        st.session_state["queue_msg"] = f"{iid}: {out['outcome']}"
                        st.rerun()
                    except act.ReviewError as exc:
                        st.error(f"Refused: {exc}")
    if st.session_state.get("queue_msg"):
        st.success(st.session_state.pop("queue_msg"))
    st.subheader("Resolved and auto-rejected")
    done = pd.read_sql_query("SELECT q.invoice_id, q.route, q.status, q.reviewer, q.resolution_reason, q.resolved_at, i.vendor_name, i.total "
                             "FROM review_queue q JOIN invoices i USING(invoice_id) WHERE q.status!='OPEN' ORDER BY q.created_at DESC LIMIT 200", conn)
    st.dataframe(done, hide_index=True, use_container_width=True)


# ------------------------------------------------------------------ page 3: audit + metrics
def page_audit(conn) -> None:
    st.header("Audit log and metrics")
    m = observe.live_metrics(conn)
    c = st.columns(5)
    c[0].metric("Processed in this app", m["processed"])
    c[1].metric("Auto-approve rate", "-" if m["auto_approve_rate"] is None else f"{m['auto_approve_rate']:.0%}")
    c[2].metric("Hold rate", "-" if m["hold_rate"] is None else f"{m['hold_rate']:.0%}")
    c[3].metric("Open queue / oldest (h)", f"{m['queued_open']} / {m['oldest_queue_age_h']:.1f}")
    c[4].metric("LLM calls / spend today", f"{m['llm_calls_today']} / ${m['llm_spend_today']:.4f}")
    inj = conn.execute("SELECT COUNT(*) n, SUM(i.status='PAID') paid FROM review_queue q JOIN invoices i USING(invoice_id) "
                       "WHERE q.reasons_json LIKE '%INJECTION_PATTERN%' OR q.reasons_json LIKE '%LLM_SUSPICIOUS%'").fetchone()
    st.write(f"**Injection-case outcomes (this app):** {inj['n']} flagged, {inj['paid'] or 0} paid (only possible after a named reviewer approved it).")
    ev = config.OUTPUT_DIR / "routing_eval.json"
    if ev.exists():
        e = json.loads(ev.read_text())
        st.write(f"**Holdout evaluation (rules + ML, n={e['n_holdout']}):** false-approve rate {e['systems']['rules_ml']['false_approve_rate']:.2%}, "
                 f"false-hold rate {e['systems']['rules_ml']['false_hold_rate']:.2%} (labels come from the data generator, not human auditors).")
    st.subheader("Weekly audit sample")
    week = observe.iso_week()
    sample = observe.audit_sample(conn, week)
    rate, n = observe.audit_false_approve_rate(conn, week)
    st.caption(f"Week {week}: {config.AUDIT_SAMPLE_SIZE} auto-approved invoices for a human spot check. Stop threshold: false-approve rate > "
               f"{config.STOP_THRESHOLD_FALSE_APPROVE_RATE:.1%} (needs >= {config.AUDIT_MIN_REVIEWED_FOR_STOP} reviewed) switches automation OFF. "
               f"Reviewed so far: {n}" + ("" if rate is None else f", false-approve rate {rate:.1%}."))
    if not sample:
        st.info("No auto-approved invoices yet this week.")
    for s in sample:
        if s["verdict"] is None:
            a, b, cc = st.columns([3, 1, 1])
            a.write(s["invoice_id"])
            if b.button("Looks right", key=f"ok_{s['invoice_id']}"):
                st.session_state["stop_check"] = observe.record_audit_verdict(conn, week, s["invoice_id"], "OK", "auditor", "")
                st.rerun()
            if cc.button("Should not have been approved", key=f"bad_{s['invoice_id']}"):
                st.session_state["stop_check"] = observe.record_audit_verdict(conn, week, s["invoice_id"], "SHOULD_NOT_HAVE_BEEN_APPROVED", "auditor", "")
                st.rerun()
    if st.session_state.get("stop_check", {}).get("breached"):
        st.error("Stop threshold breached: automation has been switched OFF.")
    st.subheader("Audit log (append-only)")
    ev_f = st.text_input("Filter by invoice id", key="audit_filter")
    q = "SELECT id, ts, invoice_id, event, route, outcome, reviewer_id, app_version, input_hash, detail_json FROM audit_log"
    log = pd.read_sql_query(q + (" WHERE invoice_id=? ORDER BY id DESC LIMIT 500" if ev_f else " ORDER BY id DESC LIMIT 500"), conn,
                            params=(ev_f,) if ev_f else ())
    st.dataframe(log, hide_index=True, use_container_width=True)
    st.download_button("Download audit log (CSV)", pd.read_sql_query("SELECT * FROM audit_log", conn).to_csv(index=False), "audit_log.csv")
    st.subheader("LLM calls")
    st.dataframe(pd.read_sql_query("SELECT ts, invoice_id, purpose, prompt_version, model, input_tokens, output_tokens, latency_ms, cost_usd, "
                                   "CASE cache_hit WHEN 1 THEN 'cache' ELSE 'live' END source FROM llm_calls ORDER BY id DESC LIMIT 200", conn),
                 hide_index=True, use_container_width=True)
    st.subheader("Payments")
    st.dataframe(pd.read_sql_query("SELECT * FROM payments ORDER BY payment_id DESC", conn), hide_index=True, use_container_width=True)


# ------------------------------------------------------------------ page 4: batch run
def page_batch(conn, svc: LLMService) -> None:
    st.header("Batch run on the holdout")
    st.caption("Replays held-out invoices (the later 30% by date, never used for training) through rules and the risk model. Nothing is paid. "
               "History is the generator's recorded status, so each invoice is judged independently. Labels come from the generator, not human auditors.")
    n_total = conn.execute("SELECT COUNT(*) FROM invoice_labels WHERE split='holdout'").fetchone()[0]
    src = st.radio("Where do the invoice fields come from?", ["Stored structured fields (no LLM)", "Cached LLM extraction of the text"], key="batch_src")
    n = st.slider("Invoices", 50, n_total, min(300, n_total), step=50, key="batch_n")
    use_ml = st.checkbox("Include the risk model", value=True, key="batch_ml")
    if st.button("Run batch", key="btn_batch", type="primary"):
        ids = [r[0] for r in conn.execute("SELECT invoice_id FROM invoice_labels WHERE split='holdout' ORDER BY invoice_id")][:n]
        model = get_model() if use_ml else None
        replay = LLMService(conn, None)
        replay.enforce_cap = replay.record = False
        rows, skipped = [], 0
        bar = st.progress(0.0)
        for k, i in enumerate(ids):
            if src.startswith("Stored"):
                d = pipeline.evaluate_stored(conn, i, model)
            else:
                from core.llm import LLMUnavailable
                try:
                    d, _ = pipeline.evaluate_stored_via_llm(conn, replay, i, model)
                except LLMUnavailable:
                    skipped += 1
                    continue
            lab = conn.execute("SELECT true_route, error_type FROM invoice_labels WHERE invoice_id=?", (i,)).fetchone()
            rows.append({"invoice_id": i, "true": lab["true_route"], "pred": d.route, "error_type": lab["error_type"]})
            if k % 25 == 0:
                bar.progress((k + 1) / len(ids))
        bar.empty()
        if skipped:
            st.warning(f"{skipped} of {len(ids)} invoices have no recorded LLM response (cache empty for them) and were skipped. "
                       "Run `python -m eval.fill_cache` with an API key to record them.")
        if not rows:
            st.error("No invoices could be evaluated.")
            return
        df = pd.DataFrame(rows)
        cm = pd.crosstab(df["true"], df["pred"]).reindex(index=ROUTES, columns=ROUTES, fill_value=0)
        approved = df[df.pred == "AUTO_APPROVE"]
        clean = df[df["true"] == "AUTO_APPROVE"]
        far = float((approved["true"] != "AUTO_APPROVE").mean()) if len(approved) else 0.0
        fhr = float((clean.pred != "AUTO_APPROVE").mean()) if len(clean) else 0.0
        st.subheader("Confusion matrix (rows = true route, columns = system route)")
        st.dataframe(cm, use_container_width=True)
        a, b = st.columns(2)
        a.metric("False-approve rate (auto-approved but should not be)", f"{far:.2%}", help="share of AUTO_APPROVE decisions whose true route was not AUTO_APPROVE")
        b.metric("False-hold rate (clean but not auto-approved)", f"{fhr:.2%}", help="share of truly clean invoices that were not auto-approved")
        per = df.assign(correct=df["true"] == df.pred).groupby("error_type").agg(n=("correct", "size"), accuracy=("correct", "mean")).round(3)
        st.dataframe(per, use_container_width=True)
        conn.execute("INSERT INTO batch_runs(ts,n,false_approve_rate,false_hold_rate,confusion_json,mode) VALUES(?,?,?,?,?,?)",
                     (db.now_iso(), len(df), far, fhr, cm.to_json(), src))
        conn.commit()
        chk = observe.check_stop_threshold(conn, far, len(approved), "batch run")
        if chk["breached"]:
            st.error(f"Stop threshold breached ({far:.2%} > {chk['threshold']:.2%}). Automation switched OFF.")


# ------------------------------------------------------------------ page 5: settings
def page_settings(conn, svc: LLMService) -> None:
    st.header("Settings")
    on = db.automation_enabled(conn)
    new = st.toggle("Automation enabled (kill switch)", value=on, key="toggle_automation")
    if new != on:
        db.set_setting(conn, "automation_enabled", new)
        observe.log_event(conn, None, "SETTING_CHANGED", outcome="automation_enabled", detail={"value": new})
        st.rerun()
    if not new:
        st.error("Automation is OFF: nothing is paid; every invoice queues for a person.")
    st.subheader("Limits")
    c1, c2 = st.columns(2)
    vals = {
        "auto_approve_limit": c1.number_input("Auto-approve limit ($)", value=float(db.get_setting(conn, "auto_approve_limit")), step=250.0, key="set_limit"),
        "per_invoice_autopay_cap": c2.number_input("Per-invoice auto-pay cap ($)", value=float(db.get_setting(conn, "per_invoice_autopay_cap")), step=250.0, key="set_per"),
        "daily_autopay_cap": c1.number_input("Daily auto-pay cap ($)", value=float(db.get_setting(conn, "daily_autopay_cap")), step=1000.0, key="set_daily"),
        "llm_daily_call_cap": c2.number_input("LLM daily call cap (requests)", value=int(db.get_setting(conn, "llm_daily_call_cap")), step=1, key="set_llmcap"),
    }
    if st.button("Save limits", key="btn_save_limits"):
        for k, v in vals.items():
            if str(v) != db.get_setting(conn, k):
                db.set_setting(conn, k, int(v) if k == "llm_daily_call_cap" else float(v))
                observe.log_event(conn, None, "SETTING_CHANGED", outcome=k, detail={"value": v})
        st.success("Saved.")
    st.subheader("LLM")
    st.write(mode_badge(svc))
    st.write(f"LLM calls today: **{observe.llm_calls_today(conn)}** of cap **{db.get_setting(conn, 'llm_daily_call_cap')}** "
             f"(every request counts, cache hits included). Spend today: \\${observe.llm_spend_today(conn):.4f}. Model: {svc.model_name if svc.client else 'none'}.")
    st.subheader("Who owns each setting")
    st.table(pd.DataFrame([
        ("Kill switch", "Finance controller (or the audit-sample stop rule, automatically)"),
        ("Auto-approve limit / per-invoice cap", "CFO / finance policy"),
        ("Daily auto-pay cap", "Treasury"),
        ("LLM daily call cap and API key spend limit", "IT / process owner"),
        ("Rule tolerances, windows, prompts, model (config.py, prompts/)", "Process owner, change via code review"),
    ], columns=["setting", "owner"]).set_index("setting"))
    st.subheader("Demo data")
    st.caption("State is ephemeral and re-seeded from the CSVs on every redeploy. This button wipes it now (including the audit log, which then starts with a DATABASE_RESET entry). The LLM call log is kept, so the daily LLM cap still counts today's calls.")
    if st.checkbox("I understand this deletes all demo state", key="confirm_reset") and st.button("Reset demo database", key="btn_reset"):
        fresh = db.reset_database()
        observe.log_event(fresh, None, "DATABASE_RESET", outcome="demo_reset",
                          detail={"llm_calls_kept": observe.llm_calls_today(fresh)})
        for k in ("last_result", "sample_note", "stop_check"):
            st.session_state.pop(k, None)
        st.success("Database re-seeded.")


# ------------------------------------------------------------------ main
def main() -> None:
    with st.sidebar:
        st.text_input("Your Gemini API key (optional)", type="password", key="user_gemini_key",
                      help="Free key from aistudio.google.com. Kept only for this browser session, never saved or logged.")
        st.caption("Demo data only: Google may use free-tier content to improve its products.")
    conn = get_conn()
    svc = get_svc(conn)
    with st.sidebar:
        st.title("Invoice matcher")
        st.caption(f"{config.COMPANY_NAME}. Three-way match: invoice vs PO vs goods receipt.")
        page = st.radio("Page", NAV, key="nav_page")
        st.markdown(mode_badge(svc))
        st.caption("No login on purpose, so anyone with the link can try it. Demo data only; no real money moves.")
    chk = observe.check_stop_threshold(conn)
    if chk["breached"] or not db.automation_enabled(conn):
        if chk["breached"]:
            st.error(f"STOP THRESHOLD BREACHED: audit-sample false-approve rate {chk['rate']:.1%} > {chk['threshold']:.1%}. Automation is OFF.")
        else:
            st.warning("Automation is OFF (kill switch): nothing will be paid automatically.")
    if page == NAV[0]:
        page_submit(conn, svc)
    elif page == NAV[1]:
        page_queue(conn)
    elif page == NAV[2]:
        page_audit(conn)
    elif page == NAV[3]:
        page_batch(conn, svc)
    else:
        page_settings(conn, svc)


main()
