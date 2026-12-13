"""Streamlit AppTest end-to-end tests (cases 1 and 5 of docs/TEST_CASES.md) with a FakeLLM, no network."""
from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from core import db, llm

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def new_app(truth) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["_llm_client_override"] = llm.FakeLLM(truth)
    return at.run()


def submit_sample(at: AppTest, name: str) -> AppTest:
    at.radio(key="nav_page").set_value("Submit an invoice").run()
    at.radio(key="submit_mode").set_value("Paste text").run()
    at.selectbox(key="sample_pick").set_value(name).run()
    at.button(key="btn_load_sample").click().run()
    return at.button(key="btn_process_text").click().run()


def payments(db_path) -> list:
    c = db.connect(db_path)
    try:
        return c.execute("SELECT * FROM payments").fetchall()
    finally:
        c.close()


def test_case1_clean_informal_email_end_to_end(db_path, truth):
    at = new_app(truth)
    assert not at.exception
    submit_sample(at, "Clean invoice (informal email)")
    assert not at.exception
    assert "Hi" in at.text_area(key="paste_text").value  # the email text was loaded
    res = at.session_state["last_result"]
    assert res.decision.route == "AUTO_APPROVE" and res.outcome == "PAID"
    assert any("Route: AUTO_APPROVE" in s.value for s in at.success)
    assert len(payments(db_path)) == 1
    at.radio(key="nav_page").set_value("Audit log & metrics").run()
    assert not at.exception
    events = " ".join(" ".join(df.value["event"].astype(str)) for df in at.dataframe if "event" in df.value.columns)
    assert "LLM_CALL" in events and "DECISION" in events and "OUTCOME" in events


def test_case5_kill_switch_then_llm_cap(db_path, truth):
    at = new_app(truth)
    at.radio(key="nav_page").set_value("Settings").run()
    at.toggle(key="toggle_automation").set_value(False).run()
    assert any("Automation is OFF" in e.value for e in at.error)
    submit_sample(at, "Clean invoice (informal email)")
    res = at.session_state["last_result"]
    assert res.outcome == "QUEUED" and "KILL_SWITCH" in [r.code for r in res.decision.reasons]
    assert payments(db_path) == []
    # switch ON again, then set the LLM cap to the number of calls made so far
    at.radio(key="nav_page").set_value("Settings").run()
    at.toggle(key="toggle_automation").set_value(True).run()
    c = db.connect(db_path)
    used = c.execute("SELECT COUNT(*) FROM llm_calls WHERE day=?", (db.today(),)).fetchone()[0]
    c.close()
    at.number_input(key="set_llmcap").set_value(used).run()
    at.button(key="btn_save_limits").click().run()
    submit_sample(at, "Clean invoice (clean template)")
    res = at.session_state["last_result"]
    assert "LLM_CAP_REACHED" in [r.code for r in res.decision.reasons] and res.outcome == "QUEUED"
    assert payments(db_path) == []
    # the structured form still works while the cap is exhausted
    at.radio(key="nav_page").set_value("Submit an invoice").run()
    at.radio(key="submit_mode").set_value("Structured form").run()
    at.button(key="btn_process_form").click().run()
    assert not at.exception
    res = at.session_state["last_result"]
    assert res.status == "decided" and res.outcome == "PAID"
    assert len(payments(db_path)) == 1


def test_every_page_renders_without_exception(db_path, truth):
    at = new_app(truth)
    for page in ("Submit an invoice", "Review queue", "Audit log & metrics", "Batch run (holdout)", "Settings"):
        at.radio(key="nav_page").set_value(page).run()
        assert not at.exception, page


def test_batch_page_runs_and_shows_confusion_matrix(db_path, truth):
    at = new_app(truth)
    at.radio(key="nav_page").set_value("Batch run (holdout)").run()
    at.slider(key="batch_n").set_value(100).run()
    at.button(key="btn_batch").click().run()
    assert not at.exception
    assert any("False-approve" in m.label for m in at.metric)
