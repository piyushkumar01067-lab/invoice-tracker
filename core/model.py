"""Layer 3c - small scikit-learn risk model.

Target: the invoice should NOT be auto-approved (true_route != AUTO_APPROVE).
Trained on the TRAIN split only, and only on invoices the rules would auto-approve (the
"residual"), because that is the only population the model is ever asked about at run time.
Logistic regression and gradient boosting are compared; LR is kept unless GB is clearly better.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from core import data_access as da
from core import rules as rules_mod
from core.features import FEATURES, compute_features
from core.trigger import injection_scan
from core.types import SEVERITY


def build_dataset(conn, params: dict | None = None) -> pd.DataFrame:
    """One row per seeded invoice: features + rules-only route + labels (for training and evaluation)."""
    params = params or config.rule_params()
    rows = conn.execute("SELECT i.invoice_id, i.seq, l.split, l.error_type, l.true_route, l.is_fraud, i.text_style "
                        "FROM invoices i JOIN invoice_labels l USING(invoice_id) ORDER BY i.seq").fetchall()
    out = []
    for r in rows:
        inv = da.invoice_record(conn, r["invoice_id"])
        t = da.seed_text(r["invoice_id"])
        inv["signals"]["injection_hits"] = injection_scan(t["text"]) if t else []  # pre-LLM regex scan
        ctx = da.build_context(conn, inv, params, seq=r["seq"])
        res = rules_mod.run_rules(inv, ctx, params)
        route = max((x.route for x in res), key=lambda k: SEVERITY[k])
        row = {"invoice_id": r["invoice_id"], "seq": r["seq"], "split": r["split"], "error_type": r["error_type"],
               "true_route": r["true_route"], "is_fraud": r["is_fraud"], "text_style": r["text_style"],
               "rules_route": route, "rules_reasons": ",".join(sorted({x.reason_code for x in res if not x.passed}))}
        row.update(compute_features(inv, ctx, params))
        out.append(row)
    return pd.DataFrame(out)


@dataclass
class RiskModel:
    pipeline: object
    kind: str
    threshold: float
    meta: dict

    def score(self, feats: dict) -> tuple[float, list[tuple[str, float]]]:
        """Probability that the invoice should not be auto-approved, and the features that drove it."""
        x = pd.DataFrame([[feats[f] for f in FEATURES]], columns=FEATURES)
        p = float(self.pipeline.predict_proba(x)[0, 1])
        return p, self.top_reasons(x)

    def top_reasons(self, x: pd.DataFrame, k: int = 3) -> list[tuple[str, float]]:
        if self.kind == "logistic":
            sc, lr = self.pipeline.steps[0][1], self.pipeline.steps[-1][1]
            contrib = lr.coef_[0] * sc.transform(x)[0]
        else:  # boosted trees: global importance x how unusual the value is
            sc = self.meta["scale"]
            contrib = np.array(self.meta["importances"]) * ((x.values[0] - np.array(sc["mean"])) / np.maximum(np.array(sc["std"]), 1e-9))
        idx = np.argsort(-np.abs(contrib))[:k]
        return [(FEATURES[i], float(contrib[i])) for i in idx]

    def predict_scores(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict_proba(df[FEATURES])[:, 1]


def _pipe(kind: str):
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000))
    return GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8,
                                      random_state=config.SEED)


def choose_threshold(y: np.ndarray, s: np.ndarray, max_fh: float) -> float:
    """Lowest threshold whose false-hold rate on clean invoices stays under max_fh (train data only)."""
    clean = max(int((y == 0).sum()), 1)
    for t in np.round(np.arange(0.05, 1.0, 0.01), 2):
        if ((s >= t) & (y == 0)).sum() / clean <= max_fh:
            return float(t)
    return 0.99


def train(df: pd.DataFrame, save: bool = True) -> RiskModel:
    tr = df[(df.split == "train") & (df.rules_route == "AUTO_APPROVE")]
    X, y = tr[FEATURES], (tr.true_route != "AUTO_APPROVE").astype(int).values
    cv = StratifiedKFold(5, shuffle=True, random_state=config.SEED)
    comp, oof = {}, {}
    for kind in ("logistic", "boosting"):
        oof[kind] = cross_val_predict(_pipe(kind), X, y, cv=cv, method="predict_proba")[:, 1]
        comp[kind] = {"cv_auc": float(roc_auc_score(y, oof[kind])), "cv_avg_precision": float(average_precision_score(y, oof[kind]))}
    kind = "boosting" if comp["boosting"]["cv_auc"] > comp["logistic"]["cv_auc"] + 0.01 else "logistic"
    pipe = _pipe(kind).fit(X, y)
    thr = choose_threshold(y, oof[kind], config.ML_MAX_FALSE_HOLD_ON_TRAIN)
    meta = {"kind": kind, "comparison": comp, "n_train_residual": int(len(tr)), "n_positive": int(y.sum()),
            "threshold": thr, "max_false_hold_on_train": config.ML_MAX_FALSE_HOLD_ON_TRAIN, "features": FEATURES,
            "selection_rule": "logistic unless boosting CV AUC is >0.01 higher (explainability)"}
    if kind == "boosting":
        meta["importances"] = pipe.feature_importances_.tolist()
        meta["scale"] = {"mean": X.mean().tolist(), "std": X.std().tolist()}
    m = RiskModel(pipe, kind, thr, meta)
    if save:
        joblib.dump(m, config.MODEL_PATH)
        (config.OUTPUT_DIR / "model_meta.json").write_text(json.dumps({k: v for k, v in meta.items() if k not in ("importances", "scale")}, indent=2))
    return m


def load_model(conn=None) -> RiskModel:
    """Load the committed model; retrain from the seeded database if the file is missing/incompatible."""
    try:
        return joblib.load(config.MODEL_PATH)
    except Exception:
        if conn is None:
            raise
        return train(build_dataset(conn))
