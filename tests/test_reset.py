"""The demo reset must not reset the daily LLM call cap."""
from __future__ import annotations

from core import db, guards, observe


def test_reset_keeps_the_llm_call_log(db_path):
    conn = db.connect(db_path)
    for _ in range(3):
        observe.log_llm_call(conn, "LIVE-0001", "extract", "extract_v1", "m", 10, 5, 12.0, 0.0, False, "ok")
    before = observe.llm_calls_today(conn)
    left = guards.llm_calls_remaining(conn)
    conn.close()
    fresh = db.reset_database(db_path)
    assert observe.llm_calls_today(fresh) == before >= 3
    assert guards.llm_calls_remaining(fresh) == left
    assert fresh.execute("SELECT COUNT(*) FROM payments").fetchone()[0] == 0          # demo state is still wiped
    fresh.close()
