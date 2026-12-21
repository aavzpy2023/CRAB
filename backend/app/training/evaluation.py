"""Metrics on a held-out set. Positive class = ncRNA (label 1)."""
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score, average_precision_score, f1_score, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score,
)


def decision_scores(model: BaseEstimator, X) -> np.ndarray:
    """P(ncRNA) when the model has predict_proba, else the signed margin (ranking only)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def default_threshold(model: BaseEstimator) -> float:
    return 0.5 if hasattr(model, "predict_proba") else 0.0


def evaluate(
    model: BaseEstimator, X, y: np.ndarray, threshold: Optional[float] = None,
) -> Dict[str, float]:
    """Metrics at ``threshold`` on the score (default: 0.5 for P(ncRNA), 0 for a margin)."""
    scores = decision_scores(model, X)
    pred = (scores > (default_threshold(model) if threshold is None else threshold)).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "roc_auc": roc_auc_score(y, scores),
        "pr_auc": average_precision_score(y, scores),
    }


class BoosterBaseline:
    """Adapts a serialized ``xgboost.Booster`` (e.g. ``Bacteria.pkl``) to ``predict_proba``.

    The booster outputs P(ncRNA), the same convention as the API.
    """

    def __init__(self, booster):
        self.booster = booster

    def predict_proba(self, X) -> np.ndarray:
        import xgboost as xgb

        p = self.booster.predict(xgb.DMatrix(X))
        return np.column_stack([1 - p, p])


def per_species_metrics(y: np.ndarray, pred: np.ndarray, groups: np.ndarray, min_n: int = 10) -> pd.DataFrame:
    """Per-group metrics on the test set. Positive class = ncRNA.

    Recall of each class (ncRNA recall, coding recall) always; precision and F1 only
    for groups with at least ``min_n`` sequences of both classes (``eligible``).
    """
    rows = []
    for group in np.unique(groups):
        m = groups == group
        yt, yp = y[m], pred[m]
        n1, n0 = int((yt == 1).sum()), int((yt == 0).sum())
        row = {
            "group": group, "n_coding": n0, "n_ncRNA": n1,
            "recall_ncRNA": float((yp[yt == 1] == 1).mean()) if n1 else np.nan,
            "recall_coding": float((yp[yt == 0] == 0).mean()) if n0 else np.nan,
            "eligible": n1 >= min_n and n0 >= min_n,
        }
        row["precision"] = precision_score(yt, yp, zero_division=0) if row["eligible"] else np.nan
        row["f1"] = f1_score(yt, yp, zero_division=0) if row["eligible"] else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
