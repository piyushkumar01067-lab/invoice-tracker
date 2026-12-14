"""Weekly audit sample and the stop rule that switches automation off."""
from __future__ import annotations

import config
from core import db, observe


def _fill_sample(conn, week, n_wrong, n_total):
    ids = [f"AUD-{i:03d}" for i in range(n_total)]
    for i in ids:
        conn.execute("INSERT INTO audit_samples(week,invoice_id,verdict,reviewer,note,ts) VALUES(?,?,NULL,NULL,NULL,?)",
                     (week, i, db.now_iso()))
    conn.commit()
    out = None
    for k, i in enumerate(ids):
        verdict = "SHOULD_NOT_HAVE_BEEN_APPROVED" if k < n_wrong else "OK"
        out = observe.record_audit_verdict(conn, week, i, verdict, "auditor", "")
    return out


def test_two_wrong_out_of_25_switches_automation_off_and_is_logged(conn):
    assert db.automation_enabled(conn)
    chk = _fill_sample(conn, "2026-W50", n_wrong=2, n_total=config.AUDIT_SAMPLE_SIZE)
    assert chk["breached"] and abs(chk["rate"] - 0.08) < 1e-9
    assert not db.automation_enabled(conn)
    assert conn.execute("SELECT COUNT(*) FROM audit_log WHERE event='STOP_THRESHOLD_BREACH'").fetchone()[0] == 1


def test_one_wrong_out_of_25_keeps_automation_on(conn):
    chk = _fill_sample(conn, "2026-W50", n_wrong=1, n_total=config.AUDIT_SAMPLE_SIZE)
    assert not chk["breached"] and db.automation_enabled(conn)


def test_stop_rule_waits_for_a_minimum_sample(conn):
    # 2 wrong out of the first 10 reviewed (20%) does not trip: fewer than AUDIT_MIN_REVIEWED_FOR_STOP reviewed
    chk = _fill_sample(conn, "2026-W50", n_wrong=2, n_total=10)
    assert 10 < config.AUDIT_MIN_REVIEWED_FOR_STOP and not chk["breached"] and db.automation_enabled(conn)


def test_earlier_weeks_do_not_dilute_this_weeks_sample(conn):
    _fill_sample(conn, "2026-W40", n_wrong=0, n_total=config.AUDIT_SAMPLE_SIZE)   # a clean earlier week
    conn.execute("DELETE FROM audit_samples WHERE week='2026-W41'")
    ids = [f"WK2-{i:03d}" for i in range(config.AUDIT_SAMPLE_SIZE)]
    for i in ids:
        conn.execute("INSERT INTO audit_samples(week,invoice_id,verdict,reviewer,note,ts) VALUES(?,?,NULL,NULL,NULL,?)",
                     ("2026-W41", i, db.now_iso()))
    conn.commit()
    for k, i in enumerate(ids):
        chk = observe.record_audit_verdict(conn, "2026-W41", i, "SHOULD_NOT_HAVE_BEEN_APPROVED" if k < 2 else "OK", "auditor", "")
    # 2 of 25 this week = 8% > 6%: stops, even though 2 of 50 across both weeks would only be 4%
    assert chk["breached"] and chk["n"] == 25 and not db.automation_enabled(conn)
