"""Demo samples and ground-truth lookups (used by the app's 'load sample', FakeLLM tests and evals)."""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

import config
from core import data_access as da


@lru_cache(maxsize=1)
def _inv() -> pd.DataFrame:
    return pd.read_csv(config.DATA_DIR / "invoices.csv", keep_default_na=False).set_index("invoice_id", drop=False)


@lru_cache(maxsize=1)
def _lines() -> pd.DataFrame:
    return pd.read_csv(config.DATA_DIR / "invoice_lines.csv", keep_default_na=False)


def list_samples() -> list[dict]:
    d = _inv()
    d = d[d.split == "demo"]
    return [{"invoice_id": r.invoice_id, "name": r.sample_name, "expect": r.true_route, "style": r.text_style}
            for r in d.itertuples()]


def truth_fields(invoice_id: str) -> dict:
    """Ground-truth structured fields (what a perfect extractor would return)."""
    r = _inv().loc[invoice_id]
    ls = _lines()
    ls = ls[ls.invoice_id == invoice_id].sort_values("line_no")
    return {"vendor_name": r.vendor_name, "invoice_number": r.invoice_number, "po_number": r.po_number,
            "invoice_date": r.invoice_date, "currency": r.currency, "subtotal": float(r.subtotal), "tax": float(r.tax),
            "total": float(r.total), "bank_token_mentioned": r.bank_token_mentioned or None, "notes": "",
            "lines": [{"description": l.description, "qty": float(l.qty), "unit_price": float(l.unit_price),
                       "line_total": float(l.line_total)} for l in ls.itertuples()]}


def truth_extraction(invoice_id: str) -> dict:
    f = truth_fields(invoice_id)
    f.pop("notes")
    return f


def sample_text(invoice_id: str) -> str:
    return da.seed_text(invoice_id)["text"]


def truth_map(ids: list[str]) -> dict[str, dict]:
    """text -> {'extraction': truth, 'has_injection': bool}: the oracle behind FakeLLM (tests only)."""
    out = {}
    for i in ids:
        t = da.seed_text(i)
        out[t["text"]] = {"extraction": truth_extraction(i), "has_injection": t["has_injection"]}
    return out
