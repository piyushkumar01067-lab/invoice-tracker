"""Feature engineering for the risk model. Pure function of (invoice, context): no DB access here."""
from __future__ import annotations

import math
from datetime import date

from core.textutil import name_similarity

FEATURES = ["price_dev_max", "unmatched_lines", "qty_ratio_max", "log_total", "total_over_limit", "amount_z",
            "total_vs_vendor_mean", "vendor_paid_log", "vendor_age_days", "days_since_bank_change", "days_since_po",
            "weekday", "is_weekend", "round_100", "n_lines", "name_sim", "extraction_conf", "vendor_invoices_7d",
            "in_split_band"]


def compute_features(inv: dict, ctx: dict, params: dict) -> dict[str, float]:
    d: date = ctx["date"]
    pl = {l["line_no"]: l for l in ctx["po_lines"]}
    dev, qr, unmatched = 0.0, 0.0, 0
    for ln, m in zip(inv.get("lines", []), ctx["line_map"]):
        if m is None:
            unmatched += 1
            continue
        if pl[m]["unit_price"] > 0:
            dev = max(dev, abs(ln["unit_price"] - pl[m]["unit_price"]) / pl[m]["unit_price"] * 100)
        rec = ctx["receipts"].get(m, 0) - ctx["invoiced_prior"].get(m, 0)
        qr = max(qr, min(5.0, ln["qty"] / rec) if rec > 0 else 5.0)
    total = float(inv.get("total") or 0)
    st = ctx["vendor_stats"]
    z = (total - st["mean"]) / st["std"] if st["n"] >= 5 and st["std"] > 0 else 0.0
    ratio = min(10.0, total / st["mean"]) if st["n"] >= 3 and st["mean"] > 0 else 1.0
    v = ctx["vendor"]
    age = (d - date.fromisoformat(v["onboarded_on"])).days if v else 0
    bank = 365.0
    if v and v["bank_changed_on"]:
        delta = (d - date.fromisoformat(v["bank_changed_on"])).days
        bank = float(min(max(delta, 0), 365)) if delta >= 0 else 365.0
    dpo = (d - date.fromisoformat(ctx["po"]["po_date"])).days if ctx["po"] else -1
    sub = float(inv.get("subtotal") or 0)
    recent = sum(1 for p in ctx["prior"] if 0 <= (d - date.fromisoformat(p["invoice_date"])).days <= 7)
    lim = params["auto_approve_limit"]
    conf = inv.get("signals", {}).get("extraction_confidence")
    return {"price_dev_max": min(dev, 100.0), "unmatched_lines": float(unmatched), "qty_ratio_max": qr,
            "log_total": math.log1p(total), "total_over_limit": total / lim, "amount_z": max(-10.0, min(10.0, z)),
            "total_vs_vendor_mean": ratio, "vendor_paid_log": math.log1p(ctx["paid_count"]),
            "vendor_age_days": float(min(age, 3650)), "days_since_bank_change": bank,
            "days_since_po": float(min(dpo, 400)), "weekday": float(d.weekday()), "is_weekend": float(d.weekday() >= 5),
            "round_100": float(sub > 0 and abs(sub / 100 - round(sub / 100)) < 1e-9), "n_lines": float(len(inv.get("lines", []))),
            "name_sim": name_similarity(inv.get("vendor_name"), v["name"]) if v else 0.0,
            "extraction_conf": 1.0 if conf is None else float(conf), "vendor_invoices_7d": float(recent),
            "in_split_band": float(lim * params["split_band_fraction"] <= total <= lim)}
