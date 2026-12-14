"""Structured form: blank or non-numeric cells are flagged as missing, never a crash and never paid."""
import math

import pytest

from core import llm, pipeline
from core.offline import OfflineExtractor
from tests.helpers import codes, payments

LINE = {"description": "Shrink Sleeve Labels 500m Roll", "qty": 10.0, "unit_price": 10.0, "line_total": 100.0}
BASE = dict(vendor_name="Young Labels Ltd.", invoice_number="FORM-1", po_number="PO-11718", invoice_date="2026-07-18",
            bank_token_mentioned="", subtotal=100.0, tax=8.25, total=108.25)


@pytest.mark.parametrize("field,value", [("qty", None), ("qty", math.nan), ("unit_price", None), ("line_total", ""), ("qty", "abc")])
def test_blank_line_cell_is_missing_not_a_crash(conn, risk_model, field, value):
    fields = dict(BASE, lines=[dict(LINE, **{field: value})])
    r = pipeline.process_structured(conn, llm.LLMService(conn, OfflineExtractor()), fields, risk_model)
    assert r.status == "decided" and r.decision.route != "AUTO_APPROVE"
    assert "MISSING_FIELDS" in codes(r) and payments(conn) == []


def test_blank_total_is_missing_not_a_crash(conn, risk_model):
    fields = dict(BASE, total=None, lines=[LINE])
    r = pipeline.process_structured(conn, llm.LLMService(conn, OfflineExtractor()), fields, risk_model)
    assert "MISSING_FIELDS" in codes(r) and payments(conn) == []
