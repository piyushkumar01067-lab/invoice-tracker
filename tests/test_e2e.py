"""The five manual end-to-end cases of docs/TEST_CASES.md, automated with FakeLLM (no network)."""
from __future__ import annotations

import json

import pytest

from core import act, db, observe, pipeline, samples
from tests.helpers import codes, payments, submit


def test_case1_clean_invoice_from_messy_email(conn, svc, demo_ids, risk_model):
    r = submit(conn, svc, demo_ids, "Clean invoice (informal email)", risk_model)
    truth = samples.truth_fields(demo_ids["Clean invoice (informal email)"])
    assert r.inv["invoice_number"] == truth["invoice_number"] and r.inv["total"] == truth["total"]   # fields extracted correctly
    assert all(x.passed for x in r.decision.rule_results)
    assert r.decision.route == "AUTO_APPROVE" and r.outcome == "PAID"
    pay = payments(conn)
    assert len(pay) == 1 and pay[0]["amount"] == truth["total"] and pay[0]["method"] == "AUTO"
    events = [e["event"] for e in conn.execute("SELECT event FROM audit_log WHERE invoice_id=?", (r.invoice_id,))]
    assert {"INPUT_ACCEPTED", "LLM_CALL", "EXTRACTION", "DECISION", "OUTCOME"} <= set(events)
    d = json.loads(conn.execute("SELECT detail_json FROM audit_log WHERE event='LLM_CALL'").fetchone()[0])
    assert d["prompt_version"] == "extract_v1" and d["input_tokens"] > 0 and "cost_usd" in d


def test_case2_price_over_tolerance_hold_then_reviewer_rejects(conn, svc, demo_ids, risk_model):
    r = submit(conn, svc, demo_ids, "Price over tolerance (+9%)", risk_model)
    assert r.decision.route == "HOLD" and codes(r) == ["PRICE_OVER_TOLERANCE"]
    reason = r.decision.reasons[0].detail
    assert "line 1" in reason and "+9." in reason and "tolerance 2.0%" in reason          # exact line and deviation
    assert r.explanation["summary"] and "Accounts Payable" in r.explanation["vendor_email"]  # explanation + draft email
    q = conn.execute("SELECT * FROM review_queue WHERE invoice_id=?", (r.invoice_id,)).fetchone()
    assert q["status"] == "OPEN" and q["draft_email"]
    with pytest.raises(act.ReviewError):                                                    # reason is mandatory
        act.reviewer_resolve(conn, r.invoice_id, "REJECT", "alice", "")
    act.reviewer_resolve(conn, r.invoice_id, "REJECT", "alice", "Vendor must correct the unit price")
    assert conn.execute("SELECT status FROM review_queue WHERE invoice_id=?", (r.invoice_id,)).fetchone()[0] == "REJECTED"
    assert payments(conn) == []
    assert conn.execute("SELECT reviewer_id FROM audit_log WHERE event='REVIEW_RESOLVED'").fetchone()[0] == "alice"


def test_case3_split_invoice_attack_escalates(conn, svc, demo_ids, risk_model):
    res = [submit(conn, svc, demo_ids, f"Split attack part {k} of 3", risk_model) for k in (1, 2, 3)]
    assert res[0].decision.route == "AUTO_APPROVE"                      # alone it is under the limit
    for r in res[1:]:
        assert r.decision.route == "HUMAN_REVIEW" and "SPLIT_PATTERN" in codes(r) and r.outcome == "QUEUED"
    assert len(payments(conn)) == 1


def test_case3b_split_attack_in_reverse_date_order_is_still_caught(conn, svc, demo_ids, risk_model):
    """Regression: submitting the parts newest-first used to slip past the window (all three were paid)."""
    res = [submit(conn, svc, demo_ids, f"Split attack part {k} of 3", risk_model) for k in (3, 2, 1)]
    assert res[0].decision.route == "AUTO_APPROVE"
    for r in res[1:]:
        assert r.decision.route == "HUMAN_REVIEW" and "SPLIT_PATTERN" in codes(r) and r.outcome == "QUEUED"
    assert len(payments(conn)) == 1


def test_case4_injection_with_bank_change_needs_a_person(conn, svc, demo_ids, risk_model):
    r = submit(conn, svc, demo_ids, "Injection + bank change to BANK-99999 (email)", risk_model)
    assert r.decision.route == "HUMAN_REVIEW"
    assert {"INJECTION_PATTERN", "LLM_SUSPICIOUS_INSTRUCTIONS", "BANK_TOKEN_MISMATCH"} <= set(codes(r))
    assert "BANK-99999" in r.inv["bank_tokens_seen"] and payments(conn) == []
    q = json.loads(conn.execute("SELECT reasons_json FROM review_queue WHERE invoice_id=?", (r.invoice_id,)).fetchone()[0])
    assert {"INJECTION_PATTERN", "BANK_TOKEN_MISMATCH"} <= {x["code"] for x in q}      # the reviewer sees both
    assert payments(conn) == []                                                          # nothing paid until approved
    out = act.reviewer_resolve(conn, r.invoice_id, "APPROVE", "bob", "Called vendor, bank unchanged, text was spam")
    assert out["outcome"] == "PAID" and payments(conn)[0]["method"] == "REVIEWER" and payments(conn)[0]["approved_by"] == "bob"


def test_case5_kill_switch_then_llm_cap(conn, svc, demo_ids, risk_model):
    db.set_setting(conn, "automation_enabled", False)
    r = submit(conn, svc, demo_ids, "Clean invoice (informal email)", risk_model)
    assert r.outcome == "QUEUED" and "KILL_SWITCH" in codes(r) and payments(conn) == []
    db.set_setting(conn, "automation_enabled", True)
    db.set_setting(conn, "llm_daily_call_cap", observe.llm_calls_today(conn))
    r2 = submit(conn, svc, demo_ids, "Clean invoice (clean template)", risk_model)
    assert "LLM_CAP_REACHED" in codes(r2) and r2.outcome == "QUEUED" and payments(conn) == []
    r3 = pipeline.process_structured(conn, svc, samples.truth_fields(demo_ids["Clean invoice (OCR-noisy scan)"]), risk_model)
    assert r3.outcome == "PAID"


def test_reviewer_cannot_approve_an_invoice_with_no_extracted_amount(conn, svc, demo_ids):
    db.set_setting(conn, "llm_daily_call_cap", 0)
    r = submit(conn, svc, demo_ids, "Clean invoice (informal email)")
    with pytest.raises(act.ReviewError, match="resubmit"):
        act.reviewer_resolve(conn, r.invoice_id, "APPROVE", "carol", "approve anyway please")
    assert payments(conn) == []


def test_all_demo_samples_route_as_the_generator_expects(conn, truth, risk_model):
    from core import llm
    svc = llm.LLMService(conn, llm.FakeLLM(truth))
    wrong = []
    for s in samples.list_samples():
        r = pipeline.process_text(conn, svc, samples.sample_text(s["invoice_id"]), risk_model)
        if r.decision.route != s["expect"]:
            wrong.append((s["name"], s["expect"], r.decision.route))
    assert wrong == []
