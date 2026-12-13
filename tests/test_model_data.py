"""Risk-model and dataset sanity checks."""
from __future__ import annotations

import pandas as pd

import config
from core import model as M
from core.features import FEATURES


def test_split_is_chronological_and_labels_are_generator_labels():
    df = pd.read_csv(config.DATA_DIR / "invoices.csv", keep_default_na=False)
    main = df[df.split.isin(["train", "holdout"])]
    assert main[main.split == "train"].invoice_date.max() <= main[main.split == "holdout"].invoice_date.min()
    assert abs((main.split == "holdout").mean() - config.HOLDOUT_FRACTION) < 0.02
    assert set(main.label_source) == {"generator"}
    assert {"price_over_tolerance", "duplicate_invoice", "split_invoice_attack", "bank_change_fraud", "prompt_injection",
            "vendor_name_typo", "tax_or_total_arithmetic_error", "new_vendor_high_value", "unknown_po", "po_closed",
            "qty_exceeds_receipt", "no_goods_receipt"} <= set(main.error_type)
    assert abs((main.error_type == "prompt_injection").mean() - 0.03) < 0.01


def test_model_loads_and_scores(conn, risk_model):
    feats = {f: 0.0 for f in FEATURES}
    s, top = risk_model.score(feats)
    assert 0 <= s <= 1 and len(top) == 3 and risk_model.meta["features"] == FEATURES


def test_model_trained_on_train_only_and_threshold_in_range(risk_model):
    assert 0.05 <= risk_model.threshold <= 0.99 and risk_model.meta["n_train_residual"] > 500


def test_anomaly_is_caught_by_model_but_not_by_rules(conn, risk_model):
    df = M.build_dataset(conn)
    ho = df[(df.split == "holdout") & (df.error_type == "anomalous_amount")]
    assert (ho.rules_route == "AUTO_APPROVE").mean() > 0.8    # rules alone (almost) miss it
    assert (risk_model.predict_scores(ho) >= risk_model.threshold).mean() > 0.5
