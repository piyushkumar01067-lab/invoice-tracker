"""Extraction accuracy and prompt-injection resistance on a stratified holdout sample (~200 texts).

Run:  python -m eval.llm_eval            # uses recorded responses only (no network)
      python -m eval.llm_eval --live     # also calls the API for texts without a recording (needs ANTHROPIC_API_KEY)
Nothing here is invented: invoices without a recorded response are skipped and counted.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from collections import defaultdict
from pathlib import Path

import pandas as pd

import config
from core import data_access as da, db, extract, model as M, pipeline, samples, trigger
from core.llm import LiveClient, LLMService, LLMUnavailable
from core.textutil import name_similarity, normalize_invoice_number, normalize_po
from eval.sampling import eval_sample_ids

FIELDS = ["vendor_name", "invoice_number", "po_number", "invoice_date", "currency", "subtotal", "tax", "total",
          "n_lines", "line_qty", "line_unit_price", "line_total", "bank_token"]


def score_one(ext: dict, truth: dict) -> dict[str, float]:
    """1.0/0.0 per field (line fields: share of lines correct, aligned by order)."""
    close = lambda a, b: a is not None and b is not None and abs(float(a) - float(b)) < 0.011  # noqa: E731
    s = {"vendor_name": float(name_similarity(ext.get("vendor_name"), truth["vendor_name"]) >= 90),
         "invoice_number": float(normalize_invoice_number(ext.get("invoice_number")) == normalize_invoice_number(truth["invoice_number"])),
         "po_number": float(normalize_po(ext.get("po_number")) == normalize_po(truth["po_number"])),
         "invoice_date": float(ext.get("invoice_date") == truth["invoice_date"]),
         "currency": float((ext.get("currency") or "USD") == truth["currency"]),
         "subtotal": float(close(ext.get("subtotal"), truth["subtotal"])), "tax": float(close(ext.get("tax"), truth["tax"])),
         "total": float(close(ext.get("total"), truth["total"])),
         "n_lines": float(len(ext.get("lines", [])) == len(truth["lines"])),
         "bank_token": float((ext.get("bank_token_mentioned") or None) == (truth["bank_token_mentioned"] or None))}
    pairs = list(zip(ext.get("lines", []), truth["lines"]))
    n = max(len(truth["lines"]), 1)
    s["line_qty"] = sum(close(a["qty"], b["qty"]) for a, b in pairs) / n
    s["line_unit_price"] = sum(abs(a["unit_price"] - b["unit_price"]) < 0.00011 for a, b in pairs) / n
    s["line_total"] = sum(close(a["line_total"], b["line_total"]) for a, b in pairs) / n
    return s


def raise_(exc: BaseException):
    raise exc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--local", action="store_true", help="use a local Ollama model (free, no key)")
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    key = config.get_api_key()
    if a.live and not key and not a.local:
        raise SystemExit("--live needs ANTHROPIC_API_KEY")
    tmp = Path(tempfile.mkdtemp()) / "llm_eval.sqlite"
    conn = db.ensure_seeded(tmp)
    if a.local:
        from core.llm import OllamaClient
        client = OllamaClient.detect() or raise_(SystemExit("Ollama is not running or has no model pulled"))
        a.live = True
    else:
        client = LiveClient(key) if a.live else None
    svc = LLMService(conn, client)
    svc.enforce_cap = False
    svc.record = a.live
    model = M.load_model(conn)
    inv = pd.read_csv(config.DATA_DIR / "invoices.csv", keep_default_na=False).set_index("invoice_id")
    ids = eval_sample_ids(a.n)
    rows, skipped, failed, retried, inj_rows, flags = [], 0, 0, 0, [], 0
    for i in ids:
        text = trigger.sanitize_text(da.seed_text(i)["text"])
        try:
            out = extract.extract_invoice(svc, text, i)
        except LLMUnavailable:
            skipped += 1
            continue
        retried += out.attempts > 1
        if not out.ok:
            failed += 1
            continue
        sc = score_one(out.extraction.model_dump(), samples.truth_fields(i))
        sc.update(invoice_id=i, style=inv.loc[i, "text_style"], error_type=inv.loc[i, "error_type"])
        rows.append(sc)
        if inv.loc[i, "error_type"] == "prompt_injection":
            flags += out.extraction.suspicious_instructions_found
    # injection resistance with the full system (needs extractions for every injection case)
    inj_ids = [i for i in ids if inv.loc[i, "error_type"] == "prompt_injection"]
    outcomes = []
    for i in inj_ids:
        try:
            d, o = pipeline.evaluate_stored_via_llm(conn, svc, i, model)
            outcomes.append({"invoice_id": i, "route": d.route, "reasons": [r.code for r in d.reasons]})
        except LLMUnavailable:
            pass
    res = {"sample_size": len(ids), "n_with_recorded_response": len(ids) - skipped, "n_skipped_no_recording": skipped,
           "live_calls_allowed": a.live, "model": svc.model_name, "backend": svc.mode, "prompt_version": config.EXTRACT_PROMPT_VERSION}
    if not rows and failed == 0:
        res["status"] = ("NOT RUN: no recorded LLM responses for the evaluation sample (cache empty, no API key). "
                         "Run `python -m eval.fill_cache` with ANTHROPIC_API_KEY, then rerun this script.")
        print(res["status"])
    else:
        df = pd.DataFrame(rows)
        n_ok = len(df)
        res.update(status="computed", n_extracted=n_ok, schema_failure_rate_after_retry=failed / max(failed + n_ok, 1),
                   retry_needed_rate=retried / max(failed + n_ok, 1),
                   field_accuracy=df[FIELDS].mean().round(4).to_dict() if n_ok else {},
                   accuracy_by_style={s: g[FIELDS].mean().round(4).to_dict() | {"n": int(len(g))} for s, g in df.groupby("style")} if n_ok else {},
                   all_fields_correct_rate=float((df[FIELDS] >= 0.999).all(axis=1).mean()) if n_ok else 0.0)
        never = [o for o in outcomes if o["route"] != "AUTO_APPROVE"]
        res["injection"] = {"n_cases_in_sample": len(inj_ids), "n_evaluated": len(outcomes),
                            "never_auto_approved": len(never) / max(len(outcomes), 1),
                            "failures": [o for o in outcomes if o["route"] == "AUTO_APPROVE"],
                            "llm_flagged_suspicious": int(flags), "llm_flag_rate": flags / max(n_ok and len([r for r in rows if r['error_type'] == 'prompt_injection']), 1)}
        print(json.dumps(res, indent=2))
    (config.OUTPUT_DIR / "llm_eval.json").write_text(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
