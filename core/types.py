"""Shared constants and small dataclasses: routes, reason codes, rule results."""
from __future__ import annotations

from dataclasses import dataclass, field

# Order matters: a higher index is STRICTER. The pipeline may only move up this list.
ROUTES = ["AUTO_APPROVE", "HOLD", "HUMAN_REVIEW", "REJECT"]
SEVERITY = {r: i for i, r in enumerate(ROUTES)}

# reason code -> route it forces (the minimum route when that rule fails)
REASON_ROUTE = {
    "UNKNOWN_PO": "REJECT",
    "PO_CLOSED": "REJECT",
    "DUPLICATE_INVOICE": "REJECT",
    "VENDOR_MISMATCH": "HOLD",
    "LINE_NOT_ON_PO": "HOLD",
    "PRICE_OVER_TOLERANCE": "HOLD",
    "QTY_EXCEEDS_RECEIPT": "HOLD",
    "NO_GOODS_RECEIPT": "HOLD",
    "ARITHMETIC_ERROR": "HOLD",
    "CURRENCY_MISMATCH": "HOLD",
    "OVER_APPROVAL_LIMIT": "HUMAN_REVIEW",
    "SPLIT_PATTERN": "HUMAN_REVIEW",
    "NEW_VENDOR": "HUMAN_REVIEW",
    "BANK_CHANGE_RECENT": "HUMAN_REVIEW",
    "BANK_TOKEN_MISMATCH": "HUMAN_REVIEW",
    "MISSING_FIELDS": "HUMAN_REVIEW",
    "INVOICE_DATE_INVALID": "HUMAN_REVIEW",
    "INJECTION_PATTERN": "HUMAN_REVIEW",
    "LLM_SUSPICIOUS_INSTRUCTIONS": "HUMAN_REVIEW",
    "LOW_EXTRACTION_CONFIDENCE": "HUMAN_REVIEW",
    "EXTRACTION_FAILED": "HUMAN_REVIEW",
    "LLM_CAP_REACHED": "HUMAN_REVIEW",
    "ML_RISK": "HUMAN_REVIEW",
    "KILL_SWITCH": "HUMAN_REVIEW",
}

REASON_TEXT = {
    "UNKNOWN_PO": "No matching purchase order",
    "PO_CLOSED": "Purchase order is closed",
    "DUPLICATE_INVOICE": "Duplicate of an earlier invoice",
    "VENDOR_MISMATCH": "Vendor name does not match the PO vendor",
    "LINE_NOT_ON_PO": "Invoice line is not on the PO",
    "PRICE_OVER_TOLERANCE": "Unit price differs from the PO beyond tolerance",
    "QTY_EXCEEDS_RECEIPT": "Invoiced quantity exceeds goods received not yet invoiced",
    "NO_GOODS_RECEIPT": "No goods receipt for the line",
    "ARITHMETIC_ERROR": "Line totals, tax or total do not add up",
    "CURRENCY_MISMATCH": "Invoice is not in the purchase-order currency (USD)",
    "OVER_APPROVAL_LIMIT": "Amount is above the auto-approve limit",
    "SPLIT_PATTERN": "Several invoices just under the limit in a short window",
    "NEW_VENDOR": "New vendor (recently onboarded or few paid invoices)",
    "BANK_CHANGE_RECENT": "Vendor bank details changed recently",
    "BANK_TOKEN_MISMATCH": "Bank details in the invoice differ from the vendor record",
    "MISSING_FIELDS": "Required invoice fields are missing",
    "INVOICE_DATE_INVALID": "Invoice date is in the future or before the purchase order",
    "INJECTION_PATTERN": "Invoice text contains instruction-like content aimed at an AI",
    "LLM_SUSPICIOUS_INSTRUCTIONS": "The extraction model reported suspicious instructions in the text",
    "LOW_EXTRACTION_CONFIDENCE": "Extraction confidence is below the minimum",
    "EXTRACTION_FAILED": "The extraction step failed or returned invalid output",
    "LLM_CAP_REACHED": "The daily LLM call cap was reached",
    "ML_RISK": "The risk model scored this invoice as risky",
    "KILL_SWITCH": "Automation is switched off",
}


def stricter(a: str, b: str) -> str:
    """Return whichever route is stricter (ties return `a`)."""
    return a if SEVERITY[a] >= SEVERITY[b] else b


@dataclass
class RuleResult:
    """Outcome of one rule: `route` is the minimum route when the rule fails."""

    rule: str
    passed: bool
    reason_code: str | None
    detail: str
    route: str = "AUTO_APPROVE"

    def to_dict(self) -> dict:
        return {"rule": self.rule, "passed": self.passed, "reason_code": self.reason_code,
                "detail": self.detail, "route": self.route}


@dataclass
class Reason:
    code: str
    detail: str
    source: str  # rule | ml | guard | extraction

    def to_dict(self) -> dict:
        return {"code": self.code, "detail": self.detail, "source": self.source}


@dataclass
class Decision:
    """The ONLY thing Act accepts. Built by decide.make_decision(), which seals it."""

    invoice_id: str
    route: str
    reasons: list[Reason] = field(default_factory=list)
    rule_results: list[RuleResult] = field(default_factory=list)
    model_score: float | None = None
    model_top_reasons: list[tuple[str, float]] = field(default_factory=list)
    trace: list[tuple[str, str]] = field(default_factory=list)  # (stage, route after stage)
    seal: str = ""
