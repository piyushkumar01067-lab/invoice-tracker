"""Layer 3d - routing: rules -> (optional) ML -> route. Seals the result so Act can trust its origin.

Only this module builds a `Decision`. It reads VALIDATED fields only (never raw LLM text) and the
route can only get stricter at each stage (guard 6).
"""
from __future__ import annotations

import hashlib
import hmac
import secrets

from core import guards
from core import rules as rules_mod
from core.features import compute_features
from core.types import REASON_ROUTE, Decision, Reason, stricter

_KEY = secrets.token_bytes(32)  # per-process secret: a Decision built elsewhere cannot carry a valid seal


def _sig(invoice_id: str, route: str, codes: list[str]) -> str:
    msg = f"{invoice_id}|{route}|{','.join(sorted(codes))}".encode()
    return hmac.new(_KEY, msg, hashlib.sha256).hexdigest()


def seal(d: Decision) -> Decision:
    d.seal = _sig(d.invoice_id, d.route, [r.code for r in d.reasons])
    return d


def verify(d: object) -> bool:
    """Guard 9: Act only accepts a Decision produced (and not altered) by this module."""
    return isinstance(d, Decision) and bool(d.seal) and hmac.compare_digest(
        d.seal, _sig(d.invoice_id, d.route, [r.code for r in d.reasons]))


def decide(invoice_id: str, inv: dict, ctx: dict, params: dict, model=None) -> Decision:
    """Run the rules, then the risk model (which can only escalate an AUTO_APPROVE), and return a sealed Decision."""
    results = rules_mod.run_rules(inv, ctx, params)
    route, reasons = "AUTO_APPROVE", []
    for r in results:
        if not r.passed:
            route = stricter(route, r.route)
            reasons.append(Reason(r.reason_code, r.detail, "rule"))
    trace = [("rules", route)]
    score, top = None, []
    if model is not None:
        score, top = model.score(compute_features(inv, ctx, params))
        if route == "AUTO_APPROVE" and score >= model.threshold:
            new = guards.assert_monotonic(route, stricter(route, REASON_ROUTE["ML_RISK"]))
            reasons.append(Reason("ML_RISK", f"risk score {score:.2f} >= threshold {model.threshold:.2f}; "
                                  f"drivers: " + ", ".join(f"{n} ({c:+.2f})" for n, c in top), "ml"))
            route = new
        trace.append(("ml", route))
    return seal(Decision(invoice_id, route, reasons, results, score, top, trace))


def failed_extraction(invoice_id: str, code: str, detail: str, extra: list[Reason] | None = None) -> Decision:
    """EXTRACTION_FAILED / LLM_CAP_REACHED: no usable fields, so the only safe route is a person."""
    reasons = [Reason(code, detail, "extraction")] + (extra or [])
    route = "AUTO_APPROVE"
    for r in reasons:
        route = stricter(route, REASON_ROUTE[r.code])
    return seal(Decision(invoice_id, route, reasons, [], None, [], [("extraction", route)]))


def escalate(d: Decision, new_route: str, reason: Reason) -> Decision:
    """A guard may tighten a decision; it can never loosen it."""
    guards.assert_monotonic(d.route, new_route)
    return seal(Decision(d.invoice_id, new_route, d.reasons + [reason], d.rule_results, d.model_score,
                         d.model_top_reasons, d.trace + [("guard", new_route)]))
