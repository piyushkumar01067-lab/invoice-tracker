"""LLM call B: reviewer summary + draft vendor email from STRUCTURED reason data only.

The raw invoice text never reaches this call. Free-text details are redacted if they look like
instructions. The result is display-only: it can never change a route, and if the call fails the
system falls back to a template built from the reason codes.
"""
from __future__ import annotations

import json

import config
from core.extract import parse_json
from core.llm import LLMCapReached, LLMService, LLMUnavailable
from core.trigger import injection_scan
from core.types import REASON_TEXT, Decision

_SYSTEM: str | None = None


def system_prompt() -> str:
    global _SYSTEM
    if _SYSTEM is None:
        _SYSTEM = (config.PROMPT_DIR / "explain_v1.txt").read_text(encoding="utf-8")
    return _SYSTEM


def _safe(s: str | None, n: int = 220) -> str:
    s = (s or "")[:n]
    return "[withheld: instruction-like text]" if injection_scan(s) else s


def build_input(decision: Decision, inv: dict, company: str) -> dict:
    return {"company": company, "invoice_number": _safe(inv.get("invoice_number"), 40),
            "vendor_name": _safe(inv.get("vendor_name"), 80), "total": inv.get("total"), "route": decision.route,
            "reasons": [{"code": r.code, "meaning": REASON_TEXT.get(r.code, r.code), "detail": _safe(r.detail)}
                        for r in decision.reasons]}


def template_explanation(data: dict) -> dict:
    """Deterministic fallback built only from reason codes (used when the LLM is unavailable)."""
    why = "; ".join(f"{r['meaning']} ({r['detail']})" if r["detail"] not in ("ok", "") else r["meaning"]
                    for r in data["reasons"]) or "no specific reason recorded"
    summary = (f"Invoice {data['invoice_number']} from {data['vendor_name']} (${data['total']:,.2f}) was routed to "
               f"{data['route']}. Reasons: {why}. Review these points before deciding.")
    email = (f"Hello,\n\nWe are reviewing invoice {data['invoice_number']} for ${data['total']:,.2f}. "
             f"Before we can process it we need your help with the following: "
             + "; ".join(r["meaning"] for r in data["reasons"]) +
             ".\nCould you please confirm or send a corrected invoice?\n\nThank you,\n"
             f"Accounts Payable, {data['company']}")
    return {"summary": summary, "vendor_email": email}


def explain(svc: LLMService, decision: Decision, inv: dict, company: str = config.COMPANY_NAME) -> dict:
    """Return {'summary','vendor_email','source'} where source is 'llm' or 'template'."""
    data = build_input(decision, inv, company)
    try:
        res = svc.call("explain", config.EXPLAIN_PROMPT_VERSION, system_prompt(), json.dumps(data, sort_keys=True),
                       config.LLM_EXPLAIN_MAX_OUTPUT_TOKENS, decision.invoice_id)
        obj = parse_json(res.text)
        summary, email = str(obj["summary"])[:900], str(obj["vendor_email"])[:1800]
        if not summary.strip() or not email.strip():
            raise ValueError("empty explanation")
        return {"summary": summary, "vendor_email": email, "source": "llm"}
    except (LLMUnavailable, LLMCapReached, ValueError, KeyError, json.JSONDecodeError):
        return {**template_explanation(data), "source": "template"}
