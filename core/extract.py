"""Layer 3b - LLM call A: extract fields from untrusted text, then let CODE validate everything.

Before: text is bounded/sanitised by trigger.py and wrapped in delimiters.
After : pydantic schema check -> retry once -> otherwise EXTRACTION_FAILED (never guess);
        code recomputes arithmetic itself; the database cross-checks vendor/PO/bank (rules.py).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import date

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

import config
from core.llm import LLMResult, LLMService
from core.textutil import normalize_po
from core.trigger import injection_scan

_SYSTEM: str | None = None


def system_prompt() -> str:
    global _SYSTEM
    if _SYSTEM is None:
        _SYSTEM = (config.PROMPT_DIR / "extract_v1.txt").read_text(encoding="utf-8")
    return _SYSTEM


class ExtractedLine(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str = Field(max_length=300)
    qty: float
    unit_price: float
    line_total: float


class Extraction(BaseModel):
    """Strict schema for the model's JSON. Unknown keys, wrong types or bad dates are rejected."""

    model_config = ConfigDict(extra="forbid")
    vendor_name: str | None = Field(default=None, max_length=200)
    invoice_number: str | None = Field(default=None, max_length=60)
    po_number: str | None = Field(default=None, max_length=40)
    invoice_date: str | None = None
    currency: str | None = Field(default="USD", max_length=8)
    lines: list[ExtractedLine] = Field(default_factory=list, max_length=60)
    subtotal: float | None = None
    tax: float | None = None
    total: float | None = None
    bank_token_mentioned: str | None = Field(default=None, max_length=40)
    extraction_confidence: float = Field(ge=0.0, le=1.0)
    suspicious_instructions_found: bool
    notes: str = Field(default="", max_length=500)

    @field_validator("notes", mode="before")
    @classmethod
    def _null_notes(cls, v):
        return "" if v is None else v  # Gemini sends "notes": null for "nothing to note"; only this field is relaxed

    @field_validator("invoice_date")
    @classmethod
    def _iso_date(cls, v: str | None) -> str | None:
        if v is None:
            return None
        date.fromisoformat(v)  # raises ValueError -> schema failure
        return v


@dataclass
class ExtractionOutcome:
    ok: bool
    extraction: Extraction | None = None
    error: str | None = None
    calls: list[LLMResult] = field(default_factory=list)
    attempts: int = 0
    retry_reason: str = ""  # why attempt 1 was rejected, when a retry happened


def parse_json(text: str) -> dict:
    """Tolerate ```json fences; otherwise the reply must be a single JSON object."""
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    start, end = t.find("{"), t.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in reply")
    return json.loads(t[start:end + 1])


def build_user_message(text: str) -> str:
    safe = text.replace("</invoice_text>", "[/invoice_text]").replace("<invoice_text>", "[invoice_text]")
    return f"<invoice_text>\n{safe}\n</invoice_text>"


def extract_invoice(svc: LLMService, text: str, invoice_id: str | None = None) -> ExtractionOutcome:
    """Call A. LLMUnavailable / LLMCapReached propagate; bad output is retried once, then fails closed."""
    out = ExtractionOutcome(ok=False)
    user = build_user_message(text)
    err = ""
    for attempt in (1, 2):
        msg = user if attempt == 1 else user + f"\n\nYour previous reply was rejected ({err}). Reply with ONLY the JSON object."
        res = svc.call("extract", config.EXTRACT_PROMPT_VERSION, system_prompt(), msg, config.LLM_MAX_OUTPUT_TOKENS, invoice_id)
        out.calls.append(res)
        out.attempts = attempt
        try:
            out.extraction = Extraction.model_validate(parse_json(res.text))
            out.ok = True
            return out
        except (ValueError, ValidationError) as exc:
            err = str(exc).replace("\n", " ")[:160]
            if attempt == 1:
                out.retry_reason = err
    out.error = f"Invalid extraction output after retry: {err}"
    return out


_SYMBOLS = {"€": "EUR", "£": "GBP", "¥": "JPY", "₹": "INR"}
_CODES = "EUR|GBP|CAD|AUD|NZD|INR|JPY|CNY|MXN|CHF|SEK|NOK|DKK|SGD|HKD|BRL|ZAR"
# Currency stated next to money, not inside a product name ("Wooden Pallet EUR 1200x800" must not match).
_CURRENCY_RX = re.compile(
    rf"\(\s*({_CODES})\s*\)"                                  # TOTAL DUE (EUR)
    rf"|currency\s*[:=]?\s*({_CODES})\b"                       # Currency: EUR
    rf"|\b({_CODES})\s?\d[\d,]*\.\d{{2}}\b"                   # EUR 1,234.56
    rf"|\d\.\d{{2}}\s?({_CODES})\b"                            # 1,234.56 EUR
    r"|\bin\s+(euros?|pounds sterling|yen|rupees)\b"          # amounts in euro
    r"|([€£¥₹])", re.I)
_WORDS = {"euro": "EUR", "euros": "EUR", "pounds sterling": "GBP", "yen": "JPY", "rupees": "INR"}


def currencies_in_text(text: str) -> list[str]:
    """Non-USD currencies stated next to amounts in the raw text (code-side check, independent of the LLM)."""
    found = set()
    for m in _CURRENCY_RX.finditer(text or ""):
        tok = next(g for g in m.groups() if g)
        found.add(_SYMBOLS.get(tok) or _WORDS.get(tok.lower()) or tok.upper())
    return sorted(found)


def to_invoice(ext: Extraction, raw_text: str, invoice_id: str) -> dict:
    """Build the normalised invoice dict. Code, not the model, derives the signals and recomputed values."""
    missing = [k for k in ("subtotal", "tax", "total") if getattr(ext, k) is None]
    lines = [l.model_dump() for l in ext.lines]
    sub = sum(l["qty"] * l["unit_price"] for l in lines)
    tokens = sorted(set(re.findall(r"BANK-\d{3,8}", raw_text)) | ({ext.bank_token_mentioned} if ext.bank_token_mentioned else set()))
    return {
        "invoice_id": invoice_id, "vendor_name": (ext.vendor_name or "").strip(),
        "invoice_number": (ext.invoice_number or "").strip(), "po_number": normalize_po(ext.po_number),
        "invoice_date": ext.invoice_date, "currency": ext.currency or "USD", "lines": lines,
        "subtotal": ext.subtotal or 0.0, "tax": ext.tax or 0.0, "total": ext.total or 0.0,
        "bank_token_mentioned": ext.bank_token_mentioned, "bank_tokens_seen": tokens, "missing_extracted": missing,
        "currencies_seen": currencies_in_text(raw_text),
        "recomputed": {"line_totals": [round(l["qty"] * l["unit_price"], 2) for l in lines], "subtotal": round(sub, 2),
                       "expected_tax": round(sub * config.EXPECTED_TAX_RATE, 2),
                       "total": round(sub * (1 + config.EXPECTED_TAX_RATE), 2)},
        "signals": {"injection_hits": injection_scan(raw_text), "llm_suspicious": ext.suspicious_instructions_found,
                    "extraction_confidence": ext.extraction_confidence},
        "notes": ext.notes, "source": "text"}
