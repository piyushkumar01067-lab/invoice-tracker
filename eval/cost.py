"""Cost per decision: every assumption is in the table below and can be overridden on the command line.

Run: python -m eval.cost [--volume 2000 --minutes 6 --rate 45 --hosting 0]
Token counts are MEASURED from recorded calls in data/llm_cache/ when they exist; otherwise they are
ESTIMATES (characters / 4 of the real prompts and texts) and are labelled as such. Prices are placeholders.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

import config
from core import explain, extract, samples
from core.data_access import _texts

OUT = config.OUTPUT_DIR


def measured_tokens() -> dict[str, dict]:
    acc: dict[str, list] = {}
    for p in config.CACHE_DIR.glob("*.json"):
        r = json.loads(p.read_text(encoding="utf-8"))
        acc.setdefault(r["prompt_version"], []).append((r["input_tokens"], r["output_tokens"]))
    return {k: {"n": len(v), "avg_in": sum(a for a, _ in v) / len(v), "avg_out": sum(b for _, b in v) / len(v)} for k, v in acc.items()}


def estimated_tokens() -> dict[str, dict]:
    import pandas as pd_
    texts = [t["text"] for t in _texts().values()][:400]
    ex_in = (len(extract.system_prompt()) + sum(len(t) for t in texts) / len(texts)) / 4
    ids = list(_texts())[:200]
    ex_out = sum(len(json.dumps(samples.truth_extraction(i))) for i in ids) / len(ids) / 4
    return {config.EXTRACT_PROMPT_VERSION: {"n": 0, "avg_in": ex_in, "avg_out": ex_out},
            config.EXPLAIN_PROMPT_VERSION: {"n": 0, "avg_in": (len(explain.system_prompt()) + 650) / 4, "avg_out": 130.0}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--volume", type=int, default=2000)
    ap.add_argument("--minutes", type=float, default=6.0, help="minutes of human time per reviewed invoice")
    ap.add_argument("--rate", type=float, default=45.0, help="loaded hourly rate of the reviewer, USD")
    ap.add_argument("--hosting", type=float, default=0.0, help="hosting USD per month (Streamlit Community Cloud free tier = 0)")
    ap.add_argument("--manual-minutes", type=float, default=8.0, help="baseline: minutes per invoice in the manual process")
    a = ap.parse_args()
    ev = json.loads((OUT / "routing_eval.json").read_text())
    cm = pd.DataFrame(ev["systems"]["rules_ml"]["confusion"])
    n = ev["systems"]["rules_ml"]["n"]
    pred = cm.sum(axis=0)
    flagged = float((pred.sum() - pred.get("AUTO_APPROVE", 0)) / n)           # explanation call share (HOLD+REVIEW+REJECT)
    reviewed = float((pred.get("HOLD", 0) + pred.get("HUMAN_REVIEW", 0)) / n)  # a person looks at these
    meas, est = measured_tokens(), estimated_tokens()
    src = {}
    tok = {}
    for v in (config.EXTRACT_PROMPT_VERSION, config.EXPLAIN_PROMPT_VERSION):
        if v in meas:
            tok[v], src[v] = meas[v], f"measured over {meas[v]['n']} recorded calls"
        else:
            tok[v], src[v] = est[v], "ESTIMATE (chars/4); no recorded calls yet"
    pi, po = config.PRICE_PER_MTOK_INPUT, config.PRICE_PER_MTOK_OUTPUT
    cost_call = lambda t: t["avg_in"] / 1e6 * pi + t["avg_out"] / 1e6 * po  # noqa: E731
    ex, xp = tok[config.EXTRACT_PROMPT_VERSION], tok[config.EXPLAIN_PROMPT_VERSION]
    llm_per = cost_call(ex) + flagged * cost_call(xp)
    human_per = reviewed * a.minutes / 60 * a.rate
    host_per = a.hosting / a.volume
    total = llm_per + human_per + host_per
    manual = a.manual_minutes / 60 * a.rate
    assumptions = [
        ("Monthly invoice volume", f"{a.volume:,}", "assumption (task default)"),
        ("LLM calls per decision", f"1 extraction + {flagged:.1%} x 1 explanation = {1 + flagged:.2f}", f"flagged share from holdout eval (rules+ML): HOLD/REVIEW/REJECT = {flagged:.1%}"),
        ("Extraction tokens in / out", f"{ex['avg_in']:.0f} / {ex['avg_out']:.0f}", src[config.EXTRACT_PROMPT_VERSION]),
        ("Explanation tokens in / out", f"{xp['avg_in']:.0f} / {xp['avg_out']:.0f}", src[config.EXPLAIN_PROMPT_VERSION]),
        ("Price per 1M tokens in / out (USD)", f"{pi} / {po}", "PLACEHOLDER: verify current pricing before quoting"),
        ("Share reviewed by a person (HOLD + HUMAN_REVIEW)", f"{reviewed:.1%}", "holdout eval, rules+ML"),
        ("Minutes per review", f"{a.minutes}", "assumption"),
        ("Loaded hourly rate (USD)", f"{a.rate}", "assumption"),
        ("Hosting per month (USD)", f"{a.hosting}", "assumption: Streamlit Community Cloud free tier"),
        ("Manual baseline minutes per invoice", f"{a.manual_minutes}", "assumption (every invoice handled by hand)"),
    ]
    out = {"assumptions": [dict(zip(("item", "value", "basis"), r)) for r in assumptions],
           "per_decision_usd": {"llm": llm_per, "human_review": human_per, "hosting": host_per, "total": total,
                                "llm_share_of_total": llm_per / total, "human_share_of_total": human_per / total},
           "monthly_usd": {"llm": llm_per * a.volume, "human_review": human_per * a.volume, "hosting": a.hosting,
                           "total": total * a.volume, "calls_per_month": a.volume * (1 + flagged)},
           "manual_baseline_per_invoice_usd": manual, "manual_baseline_monthly_usd": manual * a.volume,
           "tokens_source": src, "pricing_is_placeholder": config.PRICING_IS_PLACEHOLDER}
    (OUT / "cost.json").write_text(json.dumps(out, indent=2))
    print("| assumption | value | basis |\n|---|---|---|")
    for r in assumptions:
        print("| " + " | ".join(r) + " |")
    print(f"\nvolume x calls x price: {a.volume:,} x {1 + flagged:.2f} calls x ${(llm_per / (1 + flagged)):.5f} avg = ${llm_per * a.volume:,.2f}/month LLM")
    print(f"per decision: LLM ${llm_per:.5f} + human review ${human_per:.4f} + hosting ${host_per:.4f} = ${total:.4f}")
    print(f"share of cost: LLM {llm_per / total:.2%}, human review time {human_per / total:.2%}")
    print(f"manual baseline: ${manual:.2f}/invoice (${manual * a.volume:,.0f}/month) vs automated ${total:.4f}/invoice (${total * a.volume:,.0f}/month)")


if __name__ == "__main__":
    main()
