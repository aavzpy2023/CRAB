"""Metrics on a held-out set. Positive class = ncRNA (label 1)."""
from typing import Dict, Optional

import numpy as np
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
