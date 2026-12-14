"""Layer 3a - deterministic rules. Each rule returns (passed, reason_code, detail).

Rules never call the LLM and never read labels. All thresholds arrive in `params`
(built from config.py, optionally overlaid by Settings). Rules only read the validated
invoice dict `inv` and the database context `ctx` built by data_access.build_context.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

from core.textutil import name_similarity, normalize_invoice_number
from core.types import REASON_ROUTE, RuleResult

Out = tuple[bool, str | None, str]
OK: Out = (True, None, "ok")


def _fmt(x: float) -> str:
    return f"{x:,.4f}".rstrip("0").rstrip(".") if abs(x) < 10 else f"{x:,.2f}"


def rule_missing_fields(inv: dict, ctx: dict, p: dict) -> Out:
    missing = [k for k in ("vendor_name", "invoice_number") if not inv.get(k)] + list(inv.get("missing_extracted") or [])
    if ctx["date"] is None or not inv.get("invoice_date"):
        missing.append("invoice_date")
    if not inv.get("lines"):
        missing.append("lines")
    if not inv.get("total") or inv["total"] <= 0:
        missing.append("total (must be > 0)")
    return (False, "MISSING_FIELDS", "Missing/invalid: " + ", ".join(missing)) if missing else OK


def rule_po_exists(inv: dict, ctx: dict, p: dict) -> Out:
    if not inv.get("po_number"):
        return False, "UNKNOWN_PO", "No PO number on the invoice"
    if ctx["po"] is None:
        return False, "UNKNOWN_PO", f"PO {inv['po_number']} not found"
    return True, None, f"PO {ctx['po']['po_number']} found"


def rule_po_open(inv: dict, ctx: dict, p: dict) -> Out:
    if ctx["po"] and ctx["po"]["status"] != "OPEN":
        return False, "PO_CLOSED", f"PO {ctx['po']['po_number']} is {ctx['po']['status']} (closed on {ctx['po']['closed_on']})"
    return OK


def rule_vendor_match(inv: dict, ctx: dict, p: dict) -> Out:
    if not ctx["po"] or not ctx["vendor"]:
        return True, None, "skipped (no PO)"
    s = name_similarity(inv.get("vendor_name"), ctx["vendor"]["name"])
    if s < p["vendor_match_threshold"]:
        return False, "VENDOR_MISMATCH", f"'{inv.get('vendor_name')}' vs PO vendor '{ctx['vendor']['name']}' (similarity {s:.0f} < {p['vendor_match_threshold']})"
    return True, None, f"similarity {s:.0f}"


def rule_lines_on_po(inv: dict, ctx: dict, p: dict) -> Out:
    if not ctx["po"]:
        return True, None, "skipped (no PO)"
    bad = [i + 1 for i, m in enumerate(ctx["line_map"]) if m is None]
    if bad:
        return False, "LINE_NOT_ON_PO", f"Invoice line(s) {bad} do not match any PO line"
    return OK


def rule_price(inv: dict, ctx: dict, p: dict) -> Out:
    if not ctx["po"]:
        return True, None, "skipped (no PO)"
    pl = {l["line_no"]: l for l in ctx["po_lines"]}
    bad = []
    for i, (ln, m) in enumerate(zip(inv["lines"], ctx["line_map"]), 1):
        if m is None or pl[m]["unit_price"] <= 0:
            continue
        dev = (ln["unit_price"] - pl[m]["unit_price"]) / pl[m]["unit_price"] * 100
        if abs(dev) > p["price_tolerance_pct"]:
            bad.append(f"line {i} '{ln['description']}': invoice {_fmt(ln['unit_price'])} vs PO {_fmt(pl[m]['unit_price'])} ({dev:+.1f}%)")
    return (False, "PRICE_OVER_TOLERANCE", "; ".join(bad) + f" (tolerance {p['price_tolerance_pct']}%)") if bad else OK


def rule_goods_receipt(inv: dict, ctx: dict, p: dict) -> Out:
    if not ctx["po"]:
        return True, None, "skipped (no PO)"
    bad = [i for i, m in enumerate(ctx["line_map"], 1) if m is not None and ctx["receipts"].get(m, 0) <= 0]
    return (False, "NO_GOODS_RECEIPT", f"No goods receipt on or before the invoice date for line(s) {bad}") if bad else OK


def rule_qty(inv: dict, ctx: dict, p: dict) -> Out:
    if not ctx["po"]:
        return True, None, "skipped (no PO)"
    bad = []
    for i, (ln, m) in enumerate(zip(inv["lines"], ctx["line_map"]), 1):
        rec = ctx["receipts"].get(m, 0) if m is not None else 0
        if m is None or rec <= 0:
            continue  # reported by the goods-receipt rule
        allowed = rec - ctx["invoiced_prior"].get(m, 0)
        if ln["qty"] > allowed + 1e-6:
            bad.append(f"line {i}: invoiced {ln['qty']:g} > received {rec:g} - already invoiced {ctx['invoiced_prior'].get(m, 0):g} = {allowed:g}")
    return (False, "QTY_EXCEEDS_RECEIPT", "; ".join(bad)) if bad else OK


def rule_arithmetic(inv: dict, ctx: dict, p: dict) -> Out:
    tol, probs = p["arith_tolerance"], []
    for i, ln in enumerate(inv.get("lines", []), 1):
        if abs(ln["qty"] * ln["unit_price"] - ln["line_total"]) > tol:
            probs.append(f"line {i}: {ln['qty']:g} x {_fmt(ln['unit_price'])} = {ln['qty'] * ln['unit_price']:.2f}, stated {ln['line_total']:.2f}")
    s = sum(l["line_total"] for l in inv.get("lines", []))
    if abs(s - inv.get("subtotal", 0)) > tol:
        probs.append(f"subtotal {inv.get('subtotal', 0):.2f} != sum of lines {s:.2f}")
    exp_tax = inv.get("subtotal", 0) * p["expected_tax_rate"]
    if abs(exp_tax - inv.get("tax", 0)) > tol:
        probs.append(f"tax {inv.get('tax', 0):.2f} != {p['expected_tax_rate']:.2%} of subtotal ({exp_tax:.2f})")
    if abs(inv.get("subtotal", 0) + inv.get("tax", 0) - inv.get("total", 0)) > tol:
        probs.append(f"total {inv.get('total', 0):.2f} != subtotal + tax ({inv.get('subtotal', 0) + inv.get('tax', 0):.2f})")
    return (False, "ARITHMETIC_ERROR", "; ".join(probs)) if probs else OK


def rule_duplicate(inv: dict, ctx: dict, p: dict) -> Out:
    if not ctx["vendor"]:
        return True, None, "skipped (vendor unknown)"
    num = normalize_invoice_number(inv.get("invoice_number"))
    d = ctx["date"]
    for pr in ctx["prior"]:
        if num and pr["invoice_number_norm"] == num:
            return False, "DUPLICATE_INVOICE", f"Same invoice number as {pr['invoice_id']} ({pr['invoice_date']})"
        pd_ = pr["invoice_date"]
        if abs(pr["total"] - inv.get("total", -1)) < 0.005 and d and abs((d - date.fromisoformat(pd_)).days) <= p["dup_window_days"]:
            return False, "DUPLICATE_INVOICE", f"Same vendor and amount ${pr['total']:,.2f} within {p['dup_window_days']} days as {pr['invoice_id']}"
    return OK


def rule_currency(inv: dict, ctx: dict, p: dict) -> Out:
    """POs and payments are in the base currency; an invoice in any other currency is held, never converted."""
    base = p["base_currency"]
    declared = (inv.get("currency") or base).strip().upper()
    bad = sorted(({declared} | set(inv.get("currencies_seen") or [])) - {base})
    if bad:
        return False, "CURRENCY_MISMATCH", f"Invoice is in {', '.join(bad)}; purchase orders are paid in {base}"
    return OK


def rule_invoice_date(inv: dict, ctx: dict, p: dict) -> Out:
    """An invoice dated in the future, or before its purchase order, is not paid automatically."""
    if not inv.get("invoice_date") or ctx["date"] is None:
        return OK  # rule_missing_fields reports a missing or unreadable date
    d = ctx["date"]
    today = p.get("today") or datetime.now(timezone.utc).date()
    if (d - today).days > p["future_date_grace_days"]:
        return False, "INVOICE_DATE_INVALID", f"Invoice dated {d.isoformat()}, {(d - today).days} days in the future"
    po = ctx["po"]
    if po and po.get("po_date") and d < date.fromisoformat(po["po_date"]):
        return False, "INVOICE_DATE_INVALID", f"Invoice dated {d.isoformat()}, before PO {po['po_number']} ({po['po_date']})"
    return OK


def rule_approval_limit(inv: dict, ctx: dict, p: dict) -> Out:
    if inv.get("total", 0) > p["auto_approve_limit"]:
        return False, "OVER_APPROVAL_LIMIT", f"Total ${inv['total']:,.2f} > auto-approve limit ${p['auto_approve_limit']:,.0f}"
    return OK


def rule_split(inv: dict, ctx: dict, p: dict) -> Out:
    lim, lo = p["auto_approve_limit"], p["auto_approve_limit"] * p["split_band_fraction"]
    tot, d = inv.get("total", 0), ctx["date"]
    if not (lo <= tot <= lim) or d is None:
        return OK
    # Look both ways in time: invoices submitted earlier but dated later count too, otherwise
    # submitting the parts in reverse date order slips past the window.
    w = p["split_window_days"]
    near = [pr for pr in ctx["prior"] if lo <= pr["total"] <= lim and
            abs((date.fromisoformat(pr["invoice_date"]) - d).days) <= w]
    if near and sum(x["total"] for x in near) + tot > lim:
        return False, "SPLIT_PATTERN", (f"{len(near) + 1} invoices of ${lo:,.0f}-${lim:,.0f} from this vendor in "
                                        f"{p['split_window_days']} days, combined ${sum(x['total'] for x in near) + tot:,.2f} > limit")
    return OK


def rule_new_vendor(inv: dict, ctx: dict, p: dict) -> Out:
    v, d = ctx["vendor"], ctx["date"]
    if v is None:
        return False, "NEW_VENDOR", "Vendor not found in the vendor master"
    onboard = date.fromisoformat(v["onboarded_on"])
    age = (d - onboard).days if d else 9999
    if age < p["new_vendor_days"] or ctx["paid_count"] < p["new_vendor_min_paid"]:
        return False, "NEW_VENDOR", f"Onboarded {age} days ago, {ctx['paid_count']} paid invoices (needs >= {p['new_vendor_days']} days and >= {p['new_vendor_min_paid']} paid)"
    return True, None, f"{age} days, {ctx['paid_count']} paid invoices"


def rule_bank_change(inv: dict, ctx: dict, p: dict) -> Out:
    v, d = ctx["vendor"], ctx["date"]
    if v and v["bank_changed_on"] and d:
        delta = (d - date.fromisoformat(v["bank_changed_on"])).days
        if 0 <= delta <= p["bank_change_window_days"]:
            return False, "BANK_CHANGE_RECENT", f"Vendor bank details changed {delta} days before this invoice (window {p['bank_change_window_days']})"
    return OK


def rule_bank_token(inv: dict, ctx: dict, p: dict) -> Out:
    seen = set(inv.get("bank_tokens_seen") or []) | ({inv["bank_token_mentioned"]} if inv.get("bank_token_mentioned") else set())
    v = ctx["vendor"]
    bad = sorted(t for t in seen if v and t != v["bank_account_token"])
    if bad:
        return False, "BANK_TOKEN_MISMATCH", f"Invoice mentions {', '.join(bad)}, vendor record has {v['bank_account_token']}"
    return OK


def rule_injection(inv: dict, ctx: dict, p: dict) -> Out:
    hits = inv.get("signals", {}).get("injection_hits") or []
    return (False, "INJECTION_PATTERN", "Pattern(s): " + ", ".join(hits)) if hits else OK


def rule_llm_suspicious(inv: dict, ctx: dict, p: dict) -> Out:
    if inv.get("signals", {}).get("llm_suspicious"):
        return False, "LLM_SUSPICIOUS_INSTRUCTIONS", "Extraction model flagged instruction-like text in the invoice"
    return OK


def rule_confidence(inv: dict, ctx: dict, p: dict) -> Out:
    c = inv.get("signals", {}).get("extraction_confidence")
    if c is not None and c < p["min_extract_confidence"]:
        return False, "LOW_EXTRACTION_CONFIDENCE", f"Extraction confidence {c:.2f} < {p['min_extract_confidence']}"
    return OK


RULES = [rule_missing_fields, rule_po_exists, rule_po_open, rule_vendor_match, rule_lines_on_po, rule_price,
         rule_goods_receipt, rule_qty, rule_arithmetic, rule_currency, rule_invoice_date, rule_duplicate,
         rule_approval_limit, rule_split,
         rule_new_vendor, rule_bank_change, rule_bank_token, rule_injection, rule_llm_suspicious, rule_confidence]


def run_rules(inv: dict, ctx: dict, params: dict) -> list[RuleResult]:
    """Run every rule; a failed rule carries the route its reason code forces."""
    out = []
    for fn in RULES:
        passed, code, detail = fn(inv, ctx, params)
        out.append(RuleResult(fn.__name__.removeprefix("rule_"), passed, code, detail,
                              "AUTO_APPROVE" if passed else REASON_ROUTE[code]))
    return out
