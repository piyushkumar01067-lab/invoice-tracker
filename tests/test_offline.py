"""Offline (free, keyless) mode: the rule-based parser feeds the same pipeline and guards."""
from core import llm, pipeline, samples
from core.offline import OfflineExtractor
from tests.helpers import codes, payments


def test_offline_mode_routes_every_demo_sample_as_expected(conn, risk_model):
    svc = llm.LLMService(conn, OfflineExtractor())
    assert svc.mode == "offline" and not svc.write_cache
    wrong = []
    for s in samples.list_samples():
        r = pipeline.process_text(conn, svc, samples.sample_text(s["invoice_id"]), risk_model)
        if r.status != "decided" or r.decision.route != s["expect"]:
            wrong.append(s["name"])
    assert wrong == []


def test_offline_parser_cannot_flag_injection_but_regex_and_bank_check_still_hold(conn, risk_model):
    svc = llm.LLMService(conn, OfflineExtractor())
    r = pipeline.process_text(conn, svc, samples.sample_text("DEMO-25"), risk_model)
    assert r.decision.route == "HUMAN_REVIEW" and "LLM_SUSPICIOUS_INSTRUCTIONS" not in codes(r)
    assert {"INJECTION_PATTERN", "BANK_TOKEN_MISMATCH"} <= set(codes(r)) and payments(conn) == []


def test_garbage_text_is_never_paid(conn, risk_model):
    r = pipeline.process_text(conn, llm.LLMService(conn, OfflineExtractor()), "hello this is not an invoice at all", risk_model)
    assert r.decision.route in ("HUMAN_REVIEW", "REJECT") and payments(conn) == []  # never paid
