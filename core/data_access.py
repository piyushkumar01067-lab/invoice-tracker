"""Layer 2 - Data: everything the rules need to know about vendor, PO, receipts and history.

`build_context` is the single place that touches the database for a decision, so the rules
and the ML features see exactly the same facts. History is "invoices with a lower seq", so
evaluating a seeded invoice never peeks at the future.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta
from functools import lru_cache

from rapidfuzz import fuzz

import config
from core import db
from core.textutil import name_similarity, normalize_invoice_number, normalize_po

PAID = "PAID"


def parse_date(s) -> date | None:
    try:
        return date.fromisoformat(str(s)[:10])
    except (TypeError, ValueError):
        return None


def next_seq(conn: sqlite3.Connection) -> int:
    return (conn.execute("SELECT COALESCE(MAX(seq),0) FROM invoices").fetchone()[0]) + 1


def next_live_id(conn: sqlite3.Connection) -> str:
    """Reserve a new id immediately (atomic), so a slow LLM call cannot hand the same id to two submissions."""
    while True:
        n = conn.execute("INSERT INTO live_ids DEFAULT VALUES").lastrowid
        conn.commit()
        candidate = f"LIVE-{n:04d}"
        if not conn.execute("SELECT 1 FROM invoices WHERE invoice_id=?", (candidate,)).fetchone():
            return candidate  # (skips ids already used by an older database)


def match_lines(inv_lines: list[dict], po_lines: list[dict], threshold: float) -> list[int | None]:
    """Map each invoice line to a PO line number by fuzzy description match (each PO line used once)."""
    used: set[int] = set()
    out: list[int | None] = []
    for ln in inv_lines:
        best, best_score = None, 0.0
        for pl in po_lines:
            if pl["line_no"] in used:
                continue
            score = max(fuzz.WRatio(str(ln.get("description", "")).lower(), pl["item"].lower()),
                        fuzz.partial_ratio(pl["item"].lower(), str(ln.get("description", "")).lower()) * 0.95)
            if score > best_score:
                best, best_score = pl["line_no"], score
        if best is not None and best_score >= threshold:
            used.add(best)
            out.append(best)
        else:
            out.append(None)
    return out


def resolve_vendor(conn: sqlite3.Connection, vendor_name: str | None, po: dict | None, threshold: float) -> dict | None:
    """The PO's vendor if the PO exists, else the best fuzzy name match, else None."""
    if po:
        row = conn.execute("SELECT * FROM vendors WHERE vendor_id=?", (po["vendor_id"],)).fetchone()
        return dict(row) if row else None
    best, score = None, 0.0
    for r in conn.execute("SELECT * FROM vendors"):
        s = name_similarity(vendor_name, r["name"])
        if s > score:
            best, score = dict(r), s
    return best if best and score >= threshold else None


def build_context(conn: sqlite3.Connection, inv: dict, params: dict, seq: int | None = None) -> dict:
    """Collect vendor, PO, receipts and history as of `seq` (default: the next new invoice)."""
    seq = seq if seq is not None else next_seq(conn)
    po_no = normalize_po(inv.get("po_number"))
    po_row = conn.execute("SELECT * FROM purchase_orders WHERE po_number=?", (po_no,)).fetchone() if po_no else None
    po = dict(po_row) if po_row else None
    po_lines = [dict(r) for r in conn.execute(
        "SELECT * FROM po_lines WHERE po_number=? ORDER BY line_no", (po_no,))] if po else []
    vendor = resolve_vendor(conn, inv.get("vendor_name"), po, params["vendor_match_threshold"])
    d = parse_date(inv.get("invoice_date")) or parse_date(db.today())
    receipts: dict[int, float] = {}
    invoiced: dict[int, float] = {}
    if po:
        cutoff = (d + timedelta(days=params["receipt_grace_days"])).isoformat()
        for r in conn.execute("SELECT line_no, SUM(received_qty) q FROM goods_receipts WHERE po_number=? "
                              "AND received_date<=? GROUP BY line_no", (po_no, cutoff)):
            receipts[r["line_no"]] = r["q"]
        for r in conn.execute("SELECT il.po_line_no ln, SUM(il.qty) q FROM invoice_lines il JOIN invoices i "
                              "ON i.invoice_id=il.invoice_id WHERE i.po_number=? AND i.seq<? AND i.status=? "
                              "AND il.po_line_no IS NOT NULL GROUP BY il.po_line_no", (po_no, seq, PAID)):
            invoiced[r["ln"]] = r["q"]
    prior: list[dict] = []
    paid_count = 0
    if vendor:
        prior = [dict(r) for r in conn.execute(
            "SELECT invoice_id, invoice_number_norm, invoice_date, total, status, seq FROM invoices "
            "WHERE vendor_id=? AND seq<? ORDER BY seq", (vendor["vendor_id"], seq))]
        paid_count = int(vendor["paid_before_window"]) + sum(1 for p in prior if p["status"] == PAID)
    paid_totals = [p["total"] for p in prior if p["status"] == PAID]
    n = len(paid_totals)
    mean = sum(paid_totals) / n if n else 0.0
    std = (sum((x - mean) ** 2 for x in paid_totals) / n) ** 0.5 if n > 1 else 0.0
    return {"seq": seq, "date": d, "po": po, "po_lines": po_lines, "vendor": vendor,
            "line_map": match_lines(inv.get("lines", []), po_lines, params["line_match_threshold"]),
            "receipts": receipts, "invoiced_prior": invoiced, "prior": prior, "paid_count": paid_count,
            "vendor_stats": {"n": n, "mean": mean, "std": std}}


# ----------------------------------------------------------- stored records
def invoice_record(conn: sqlite3.Connection, invoice_id: str) -> dict:
    """Rebuild the normalised invoice dict from the invoices/invoice_lines tables."""
    r = conn.execute("SELECT * FROM invoices WHERE invoice_id=?", (invoice_id,)).fetchone()
    if r is None:
        raise KeyError(invoice_id)
    lines = [dict(x) for x in conn.execute("SELECT * FROM invoice_lines WHERE invoice_id=? ORDER BY line_no", (invoice_id,))]
    rec = dict(r)
    rec["lines"] = lines
    rec["signals"] = {"injection_hits": [], "llm_suspicious": False, "extraction_confidence": None}
    return rec


@lru_cache(maxsize=1)
def _texts() -> dict[str, dict]:
    out: dict[str, dict] = {}
    if config.TEXT_FILE.exists():
        with open(config.TEXT_FILE, encoding="utf-8") as f:
            for line in f:
                t = json.loads(line)
                out[t["invoice_id"]] = t
    return out


def seed_text(invoice_id: str) -> dict | None:
    """The generated messy text record {invoice_id, style, has_injection, text} for a seeded/demo invoice."""
    return _texts().get(invoice_id)
