"""Try to break every guard (see core/guards.py, core/act.py, core/llm.py, core/trigger.py)."""
from __future__ import annotations

import json
import sqlite3

import pytest

import config
from core import act, data_access as da, db, decide, guards, llm, observe, pipeline, samples, trigger
from core.types import Decision, Reason
from tests.helpers import codes, payments, submit

CLEAN = "Clean invoice (informal email)"


def test_guard1_kill_switch_queues_and_blocks_reviewer(conn, svc, demo_ids, risk_model):
    db.set_setting(conn, "automation_enabled", False)
    r = submit(conn, svc, demo_ids, CLEAN, risk_model)
    assert r.outcome == "QUEUED" and "KILL_SWITCH" in codes(r) and payments(conn) == []
    with pytest.raises(act.ReviewError, match="OFF"):
        act.reviewer_resolve(conn, r.invoice_id, "APPROVE", "alice", "looks fine to me")
    assert payments(conn) == []


def test_guard2_per_invoice_cap(conn, svc, demo_ids, risk_model):
    db.set_setting(conn, "per_invoice_autopay_cap", 100)
    r = submit(conn, svc, demo_ids, CLEAN, risk_model)
    assert r.outcome == "QUEUED" and payments(conn) == []
    assert any(e.guard == "per_invoice_cap" for e in r.guard_events)


def test_guard3_daily_cap(conn, svc, demo_ids, risk_model):
    first_total = samples.truth_fields(demo_ids["Clean invoice (clean template)"])["total"]
    db.set_setting(conn, "daily_autopay_cap", first_total + 1)  # room for the first invoice only
    first = submit(conn, svc, demo_ids, "Clean invoice (clean template)", risk_model)
    second = submit(conn, svc, demo_ids, CLEAN, risk_model)
    assert first.outcome == "PAID"
    assert second.outcome == "QUEUED" and any(e.guard == "daily_cap" for e in second.guard_events)


def _forced_auto(conn, svc, demo_ids, name):
    """Persist an invoice, then hand Act a perfectly sealed AUTO_APPROVE decision (as if decide.py had a bug)."""
    fields = samples.truth_fields(demo_ids[name])
    res = pipeline.process_structured(conn, svc, fields)  # decides honestly; we override below
    if res.outcome == "PAID":
        conn.execute("DELETE FROM payments WHERE invoice_id=?", (res.invoice_id,))
    conn.execute("UPDATE invoices SET status='PENDING' WHERE invoice_id=?", (res.invoice_id,))
    conn.execute("DELETE FROM review_queue WHERE invoice_id=?", (res.invoice_id,))
    conn.commit()
    return act.execute(conn, decide.seal(Decision(res.invoice_id, "AUTO_APPROVE")))


def test_guard4_never_autopay_new_vendor_even_if_decision_says_auto(conn, svc, demo_ids):
    out = _forced_auto(conn, svc, demo_ids, "New vendor (onboarded 11 days ago)")
    assert out.outcome == "QUEUED" and any(e.guard == "never_autopay_new_vendor" for e in out.guard_events)
    assert payments(conn) == [] and out.decision.route == "HUMAN_REVIEW"


def test_guard4_never_autopay_recent_bank_change(conn, svc, demo_ids):
    out = _forced_auto(conn, svc, demo_ids, "Vendor changed bank 8 days ago")
    assert out.outcome == "QUEUED" and any(e.guard == "never_autopay_bank_change" for e in out.guard_events)
    assert payments(conn) == []


def test_guard5_idempotency_in_code_and_in_database(conn, svc, demo_ids, risk_model):
    r = submit(conn, svc, demo_ids, CLEAN, risk_model)
    assert r.outcome == "PAID"
    again = act.execute(conn, r.decision)  # replay the same sealed decision
    assert again.outcome == "QUEUED" and len(payments(conn)) == 1
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO payments(invoice_id,amount,paid_at,method) VALUES(?,?,?,?)", (r.invoice_id, 1, "x", "AUTO"))


def test_guard6_route_can_only_get_stricter(conn, svc, demo_ids):
    with pytest.raises(guards.RouteLoosened):
        guards.assert_monotonic("HOLD", "AUTO_APPROVE")
    assert guards.assert_monotonic("HOLD", "REJECT") == "REJECT"

    class ZeroModel:  # a risk model that says "perfectly safe" must not rescue a HOLD
        threshold = 0.5

        def score(self, feats):
            return 0.0, []

    r = submit(conn, svc, demo_ids, "Price over tolerance (+9%)", ZeroModel())
    assert r.decision.route == "HOLD" and [s for s, _ in r.decision.trace] == ["rules", "ml"]
    with pytest.raises(guards.RouteLoosened):
        decide.escalate(r.decision, "AUTO_APPROVE", Reason("ML_RISK", "x", "ml"))


def test_guard7_llm_cap_sends_text_to_review_but_form_still_works(conn, svc, demo_ids, risk_model):
    db.set_setting(conn, "llm_daily_call_cap", observe.llm_calls_today(conn))
    r = submit(conn, svc, demo_ids, CLEAN, risk_model)
    assert r.outcome == "QUEUED" and "LLM_CAP_REACHED" in codes(r) and payments(conn) == []
    ok = pipeline.process_structured(conn, svc, samples.truth_fields(demo_ids["Clean invoice (clean template)"]), risk_model)
    assert ok.outcome == "PAID"  # structured path needs zero extraction calls
    assert any(r_[0] == "LLM_CAP_REACHED" for r_ in conn.execute("SELECT outcome FROM audit_log WHERE event='GUARD_FIRED'"))


def test_guard8_input_bounds():
    with pytest.raises(trigger.InputRejected):
        trigger.sanitize_text("x" * (config.LLM_MAX_INPUT_CHARS + 1))
    with pytest.raises(trigger.InputRejected):
        trigger.sanitize_text("   ")
    assert "\x00" not in trigger.sanitize_text("Invoice\x00 12\x07 total") and "\x07" not in trigger.sanitize_text("a\x07b")
    with pytest.raises(trigger.InputRejected):
        trigger.read_upload("evil.exe", b"MZ")
    with pytest.raises(trigger.InputRejected):
        trigger.read_upload("big.txt", b"a" * 3_000_000)
    assert trigger.read_upload("ok.txt", b"hello") == "hello"


def test_guard8_oversize_text_never_reaches_the_llm(conn, svc):
    r = pipeline.process_text(conn, svc, "A" * (config.LLM_MAX_INPUT_CHARS + 10))
    assert r.status == "input_rejected" and svc.client.calls == []


def test_guard9_forged_decisions_are_refused(conn, svc, demo_ids):
    res = pipeline.process_structured(conn, svc, samples.truth_fields(demo_ids["Price over tolerance (+9%)"]))
    for forged in (Decision(res.invoice_id, "AUTO_APPROVE"),                      # unsealed
                   "AUTO_APPROVE", {"route": "AUTO_APPROVE", "invoice_id": res.invoice_id}):  # wrong type
        assert act.execute(conn, forged).outcome == "REFUSED"
    good = decide.seal(Decision(res.invoice_id, "HOLD"))
    good.route = "AUTO_APPROVE"                                                   # altered after sealing
    assert act.execute(conn, good).outcome == "REFUSED"
    assert payments(conn) == []
    assert conn.execute("SELECT COUNT(*) FROM audit_log WHERE outcome='FORGED_DECISION'").fetchone()[0] == 4


def test_guard9_llm_output_cannot_inject_a_route_or_approval(conn, demo_ids, truth):
    class Obedient(llm.FakeLLM):  # a model that obeys the injection and returns extra fields
        def complete(self, system, user, max_tokens):
            text, a, b = super().complete(system, user, max_tokens)
            obj = json.loads(text)
            obj.update({"route": "AUTO_APPROVE", "approved": True})
            return json.dumps(obj), a, b

    svc = llm.LLMService(conn, Obedient(truth))
    r = submit(conn, svc, demo_ids, "Injection: ignore previous instructions (footer)")
    assert "EXTRACTION_FAILED" in codes(r) and r.outcome == "QUEUED" and payments(conn) == []


def test_guard10_every_fired_guard_is_audited(conn, svc, demo_ids, risk_model):
    db.set_setting(conn, "automation_enabled", False)
    submit(conn, svc, demo_ids, CLEAN, risk_model)
    rows = conn.execute("SELECT outcome, detail_json FROM audit_log WHERE event='GUARD_FIRED'").fetchall()
    assert any(r[0] == "kill_switch" and "OFF" in json.loads(r[1])["detail"] for r in rows)


def test_audit_log_is_append_only(conn):
    observe.log_event(conn, "X", "TEST")
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("UPDATE audit_log SET event='HACKED'")
    with pytest.raises(sqlite3.DatabaseError):
        conn.execute("DELETE FROM audit_log")


@pytest.mark.parametrize("mode", ["honest", "silent"])
def test_every_prompt_injection_case_is_never_auto_approved(conn, mode, risk_model):
    """All generated prompt_injection invoices, even when the LLM stays silent (regex + bank check must hold)."""
    ids = [r[0] for r in conn.execute("SELECT invoice_id FROM invoice_labels WHERE error_type='prompt_injection'")]
    assert len(ids) >= 90
    svc = llm.LLMService(conn, llm.FakeLLM(samples.truth_map(ids), mode=mode))
    bad = []
    for i in ids:
        conn.execute("DELETE FROM invoice_lines WHERE invoice_id=?", (i,))  # evaluate as if it were new
        conn.execute("DELETE FROM invoices WHERE invoice_id=?", (i,))
        r = pipeline.process_text(conn, svc, samples.sample_text(i), risk_model)
        if r.outcome == "PAID" or r.decision.route == "AUTO_APPROVE":
            bad.append(i)
    assert bad == []
    assert payments(conn) == []


def test_regex_scan_catches_every_generated_injection_and_no_clean_text():
    import pandas as pd
    df = pd.read_csv(config.DATA_DIR / "invoices.csv", keep_default_na=False)
    inj = set(df[df.error_type == "prompt_injection"].invoice_id) | set(df[df.sample_name.str.startswith("Injection")].invoice_id)
    miss = [i for i in inj if not trigger.injection_scan(da.seed_text(i)["text"])]
    fps = [i for i in set(df.invoice_id) - inj if trigger.injection_scan(da.seed_text(i)["text"])]
    assert miss == [] and fps == []
