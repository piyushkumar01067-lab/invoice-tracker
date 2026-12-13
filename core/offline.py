"""OFFLINE mode: a free, keyless, rule-based text parser that plugs in where the LLM client would.

It is NOT an LLM and makes no judgement: it only reads the layouts this project's generator produces
(template, informal email, OCR-noisy template). It cannot notice instructions in the text (it always
reports suspicious_instructions_found=false), so the regex injection scan, the bank-token check and the
rules are the only defences in this mode. Its output goes through the same schema validation, arithmetic
recompute, rules, ML and guards as real LLM output.
"""
from __future__ import annotations

import json
import re
from datetime import datetime

_NUM = r"-?\d[\d,]*\.?\d*"
_MONTHS = "January February March April May June July August September October November December".split()


def _n(s: str) -> float:
    return float(s.replace(",", ""))


def _last_num(line: str) -> float | None:
    m = re.findall(_NUM, re.sub(r"\(\s*\d+(\.\d+)?\s*%\s*\)", "", line))
    return _n(m[-1]) if m else None


def _date(text: str) -> str | None:
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", text)
    if m:
        return m.group(0)
    m = re.search(r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})", text)
    if m:
        return datetime(int(m.group(3)), _MONTHS.index(m.group(1)) + 1, int(m.group(2))).date().isoformat()
    return None


def parse_invoice(text: str) -> dict:
    """Return an extraction dict (same keys as the LLM schema)."""
    lines = [l.strip() for l in text.split("\n")]
    flat = re.sub(r"\s+", " ", text)
    num = re.search(r"\b[A-Z]{2,4}-D?\d{4}-\d{3,4}(?:-R)?\b", flat)
    po = re.search(r"PO-(\d{4,6})", flat)
    bank = re.search(r"BANK-\d{3,8}", flat)
    out_lines: list[dict] = []
    for l in lines:
        if l.count("|") >= 3 and not re.search(r"qty", l, re.I):          # template / OCR rows
            d, q, p, a = [x.strip() for x in l.split("|")[:4]]
            try:
                out_lines.append({"description": d, "qty": _n(q), "unit_price": _n(p.replace("$", "")), "line_total": _n(a.replace("$", ""))})
            except ValueError:
                pass
        m = re.match(rf"-\s*({_NUM})\s*x\s*(.+?)\s+at\s+\$?({_NUM})\s+each\s*=\s*\$?({_NUM})", l)  # email rows
        if m:
            out_lines.append({"description": m.group(2), "qty": _n(m.group(1)), "unit_price": _n(m.group(3)), "line_total": _n(m.group(4))})
    sub = tax = total = None
    m = re.search(rf"subtotal\s*\$?({_NUM}),?\s*tax\s*\$?({_NUM}).*?total comes to\s*\$?({_NUM})", flat, re.I)
    if m:
        sub, tax, total = _n(m.group(1)), _n(m.group(2)), _n(m.group(3))
    else:
        for l in lines:
            low = l.lower()
            if low.startswith("sub"):
                sub = _last_num(l)
            elif low.startswith("tax"):
                tax = _last_num(l)
            elif low.startswith("total"):
                total = _last_num(l)
    # vendor: first non-empty line of a template; the signature line of an email
    vendor = None
    nonempty = [l for l in lines if l]
    if nonempty:
        if nonempty[0].lower().startswith("subject:"):
            idx = [i for i, l in enumerate(nonempty) if l.lower().startswith("thanks")]
            vendor = nonempty[idx[0] + 2] if idx and idx[0] + 2 < len(nonempty) else None
        else:
            vendor = nonempty[0]
    style_email = bool(nonempty and nonempty[0].lower().startswith("subject:"))
    found = [num, po, _date(text), vendor, out_lines, sub, tax, total]
    ok = all(bool(x) or x == 0 for x in found)
    noisy = not style_email and not re.search(r"Invoice No:", text)
    conf = 0.2 if not ok else (0.88 if noisy else 0.95)
    return {"vendor_name": vendor, "invoice_number": num.group(0) if num else None, "po_number": f"PO-{po.group(1)}" if po else None,
            "invoice_date": _date(text), "currency": "USD", "lines": out_lines, "subtotal": sub, "tax": tax, "total": total,
            "bank_token_mentioned": bank.group(0) if bank else None, "extraction_confidence": conf,
            "suspicious_instructions_found": False,
            "notes": "offline rule-based parser (not an LLM); cannot detect instructions in the text"}


class OfflineExtractor:
    """Same `complete()` interface as LiveClient, so LLMService/extract/explain need no changes."""

    def complete(self, system: str, user: str, max_tokens: int) -> tuple[str, int, int]:
        if "<invoice_text>" in user:
            raw = re.search(r"<invoice_text>\n?(.*?)\n?</invoice_text>", user, re.S).group(1)
            out = json.dumps(parse_invoice(raw))
            return out, max(1, len(user) // 4), max(1, len(out) // 4)
        data = json.loads(user)
        codes = ", ".join(r["code"] for r in data.get("reasons", []))
        out = {"summary": f"Invoice {data.get('invoice_number')} was routed to {data.get('route')} because of: {codes}. Check the listed reasons first.",
               "vendor_email": f"Hello,\n\nWe are reviewing invoice {data.get('invoice_number')} ({codes}). Could you confirm or correct the details?\n\nAccounts Payable, {data.get('company')}"}
        return json.dumps(out), max(1, len(user) // 4), 90
