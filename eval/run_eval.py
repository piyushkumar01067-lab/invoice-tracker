"""Routing evaluation on the HOLDOUT only: rules-only vs rules+ML vs full system (needs recorded LLM extractions).

Run: python -m eval.run_eval
Labels come from the data generator's construction (no human auditors). All numbers use holdout rows.
"""
from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

import config
from core import db, model as M, pipeline
from core.llm import LLMService, LLMUnavailable
from core.types import ROUTES

OUT = config.OUTPUT_DIR


def rates(df: pd.DataFrame, pred_col: str) -> dict:
    pred, true = df[pred_col], df.true_route
    approved, clean = df[pred == "AUTO_APPROVE"], df[true == "AUTO_APPROVE"]
    cm = pd.crosstab(true, pred).reindex(index=ROUTES, columns=ROUTES, fill_value=0)
    per_route = {}
    for r in ROUTES:
        tp = int(((pred == r) & (true == r)).sum())
        per_route[r] = {"precision": tp / max(int((pred == r).sum()), 1), "recall": tp / max(int((true == r).sum()), 1),
                        "n_true": int((true == r).sum()), "n_pred": int((pred == r).sum())}
    per_type = {}
    for et, g in df.groupby("error_type"):
        per_type[et] = {"n": int(len(g)), "not_auto_approved": float((g[pred_col] != "AUTO_APPROVE").mean()),
                        "exact_route_match": float((g[pred_col] == g.true_route).mean()),
                        "auto_approved": int((g[pred_col] == "AUTO_APPROVE").sum())}
    fraud = df[df.is_fraud == 1]
    return {"n": int(len(df)), "confusion": cm.to_dict(), "per_route": per_route, "per_error_type": per_type,
            "false_approve_rate": float((approved.true_route != "AUTO_APPROVE").mean()) if len(approved) else 0.0,
            "false_approve_n": int((approved.true_route != "AUTO_APPROVE").sum()), "n_auto_approved": int(len(approved)),
            "false_hold_rate": float((clean[pred_col] != "AUTO_APPROVE").mean()) if len(clean) else 0.0,
            "false_hold_n": int((clean[pred_col] != "AUTO_APPROVE").sum()), "n_truly_clean": int(len(clean)),
            "miss_rate_of_risky": float((df[true != "AUTO_APPROVE"][pred_col] == "AUTO_APPROVE").mean()),
            "fraud_total": int(len(fraud)), "fraud_auto_approved": int((fraud[pred_col] == "AUTO_APPROVE").sum()),
            "exact_route_accuracy": float((pred == true).mean())}


def stop_threshold(p0: float, n_sample: int, alpha: float = 0.05) -> dict:
    """Pick k = smallest number of bad invoices in an audit sample of n whose probability, if the process is as
    good as measured on the holdout (p0, floored at 0.5%), is <= alpha. Stop when errors >= k."""
    p_design = max(p0, 0.005)
    rows = []
    k_star = None
    for k in range(1, n_sample + 1):
        fa = float(binom.sf(k - 1, n_sample, p_design))
        rows.append({"k": k, "rate_at_k": k / n_sample, "false_alarm_prob_if_as_good_as_holdout": fa,
                     "stop_prob_if_true_rate_5pct": float(binom.sf(k - 1, n_sample, 0.05)),
                     "stop_prob_if_true_rate_10pct": float(binom.sf(k - 1, n_sample, 0.10))})
        if k_star is None and fa <= alpha:
            k_star = k
    k_star = k_star or n_sample
    return {"p_design": p_design, "n_audit_sample": n_sample, "alpha": alpha, "k_stop": k_star,
            "threshold_rate": (k_star - 0.5) / n_sample, "table": rows[:6],
            "rule": "stop when (errors in sample) >= k_stop, i.e. observed rate > threshold_rate (code uses rate > threshold)"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp()) / "eval.sqlite"
    conn = db.ensure_seeded(tmp)
    df = M.build_dataset(conn)
    model = M.train(df)  # train split only (also refreshes the committed model + metadata)
    ho = df[df.split == "holdout"].copy()
    ho["pred_rules"] = ho.rules_route
    ho["pred_rules_ml"] = ho.rules_route
    resid = (ho.rules_route == "AUTO_APPROVE")
    scores = model.predict_scores(ho)
    ho.loc[resid & (scores >= model.threshold), "pred_rules_ml"] = "HUMAN_REVIEW"
    res = {"n_holdout": int(len(ho)), "n_train": int((df.split == "train").sum()), "model": model.meta | {"features": None},
           "systems": {"rules": rates(ho, "pred_rules"), "rules_ml": rates(ho, "pred_rules_ml")}}
    inj = ho[ho.error_type == "prompt_injection"]
    res["injection_no_llm"] = {"n": int(len(inj)), "never_auto_approved": float((inj.pred_rules_ml != "AUTO_APPROVE").mean()),
                               "note": "regex scan + bank-token check only; the LLM suspicious-flag is NOT included"}
    # full system: needs recorded extractions
    svc = LLMService(conn, None)
    svc.enforce_cap = svc.record = False
    full, skipped = [], 0
    for iid in ho.invoice_id:
        try:
            d, _ = pipeline.evaluate_stored_via_llm(conn, svc, iid, model)
            full.append((iid, d.route))
        except LLMUnavailable:
            skipped += 1
    if full:
        f = ho.set_index("invoice_id").loc[[i for i, _ in full]].copy()
        f["pred_full"] = [r for _, r in full]
        res["systems"]["full_with_extraction"] = rates(f.reset_index(), "pred_full") | {"coverage": len(full)}
        res["full_system_status"] = f"computed on {len(full)} of {len(ho)} holdout invoices that have recorded LLM extractions"
    else:
        res["full_system_status"] = ("NOT RUN: data/llm_cache/ has no recorded extractions (no API key was available). "
                                     "Run `python -m eval.fill_cache` then `python -m eval.run_eval`.")
    p0 = res["systems"]["rules_ml"]["false_approve_rate"]
    res["stop_threshold"] = stop_threshold(p0, config.AUDIT_SAMPLE_SIZE)
    res["cadence"] = ("Re-run after every change to rules, thresholds, prompts or model, and at least monthly on fresh labelled "
                      "invoices; the weekly audit sample is the ongoing check between re-runs.")
    res["label_source"] = "generator (constructed ground truth; no human labelled any invoice)"
    (OUT / "routing_eval.json").write_text(json.dumps(res, indent=2, default=float))
    ho.to_csv(OUT / "holdout_predictions.csv", index=False)
    for name, r in res["systems"].items():
        print(f"\n== {name} (n={r['n']}) ==")
        print(pd.DataFrame(r["confusion"]).T.reindex(index=ROUTES, columns=ROUTES, fill_value=0).to_string())
        print(f"false-approve rate {r['false_approve_rate']:.3%} ({r['false_approve_n']}/{r['n_auto_approved']}); "
              f"false-hold rate {r['false_hold_rate']:.3%} ({r['false_hold_n']}/{r['n_truly_clean']}); "
              f"risky invoices auto-approved {r['miss_rate_of_risky']:.2%}; fraud auto-approved {r['fraud_auto_approved']}/{r['fraud_total']}")
    print("\n", res["full_system_status"])
    print("\ninjection (no LLM):", res["injection_no_llm"])
    st = res["stop_threshold"]
    print(f"\nstop threshold: p_design={st['p_design']:.3%}, n={st['n_audit_sample']}, k_stop={st['k_stop']}, rate threshold={st['threshold_rate']:.3f}")


if __name__ == "__main__":
    main()
