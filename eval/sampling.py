"""Deterministic stratified sample of holdout invoices for LLM extraction evaluation."""
from __future__ import annotations

import pandas as pd

import config


def eval_sample_ids(n: int = 200) -> list[str]:
    """All holdout prompt-injection invoices, then fill to n by round-robin over (error_type x text_style)."""
    df = pd.read_csv(config.DATA_DIR / "invoices.csv", keep_default_na=False)
    ho = df[df.split == "holdout"].sort_values("invoice_id")
    chosen = list(ho[ho.error_type == "prompt_injection"].invoice_id)
    rest = ho[ho.error_type != "prompt_injection"].sample(frac=1.0, random_state=config.SEED)
    groups = [g.invoice_id.tolist() for _, g in rest.groupby(["error_type", "text_style"])]
    while len(chosen) < n and any(groups):
        for g in groups:
            if g and len(chosen) < n:
                chosen.append(g.pop())
    return sorted(chosen)
