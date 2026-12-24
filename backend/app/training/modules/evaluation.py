"""Metrics on a held-out set. Positive class = ncRNA (label 1)."""
from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score,
)


def _is_booster(model) -> bool:
    """A raw ``xgboost.Booster``, which has neither ``predict_proba`` nor ``decision_function``.

    ``app/models/Bacteria.pkl`` is a Booster, not the sklearn wrapper, and it is the only model
    artefact the repository ships, so steps 7, 13 and 14 reach the published model only through here.
    """
    import xgboost

    return isinstance(model, xgboost.Booster)


def decision_scores(model: BaseEstimator, X) -> np.ndarray:
    """P(ncRNA) when the model has predict_proba, else the signed margin (ranking only).

    A Booster's own ``predict`` already returns P(ncRNA) for ``binary:logistic``, so it is read
    through a DMatrix and needs no calibration; ``X`` carries the feature names the model was fitted
    with, which is what lets the DMatrix line its columns up.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    if _is_booster(model):
        import xgboost

        return np.asarray(model.predict(xgboost.DMatrix(X)), dtype=float)
    raise TypeError(
        f"{type(model).__name__} has neither predict_proba nor decision_function and is not an "
        "xgboost.Booster, so there is no score to threshold")


def default_threshold(model: BaseEstimator) -> float:
    """0.5 on a probability, 0 on a margin. A Booster emits a probability, not a margin.

    The branches are in the order ``decision_scores`` uses them, so the two cannot disagree about
    what kind of score a model produces.
    """
    if hasattr(model, "predict_proba"):
        return 0.5
    if hasattr(model, "decision_function"):
        return 0.0
    return 0.5 if _is_booster(model) else 0.0


def evaluate(
    model: BaseEstimator, X, y: np.ndarray, threshold: Optional[float] = None,
) -> Dict[str, float]:
    """Metrics at ``threshold`` on the score (default: 0.5 for P(ncRNA), 0 for a margin).

    ``specificity`` is recall of the coding class, TN / (TN + FP). It is reported because the paper
    states it, but read it with care on the imbalanced run: with ~141 coding sequences per ncRNA it
    is dominated by true negatives and stays near 1 whatever the model does.
    """
    scores = decision_scores(model, X)
    pred = (scores > (default_threshold(model) if threshold is None else threshold)).astype(int)
    negatives = (y == 0)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "specificity": float((pred[negatives] == 0).mean()) if negatives.any() else float("nan"),
        "mcc": matthews_corrcoef(y, pred),
        "roc_auc": roc_auc_score(y, scores),
        "pr_auc": average_precision_score(y, scores),
    }


def external_metrics(y: np.ndarray, score: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    """Everything the External Validation section reports, for one species and one tool.

    Takes the binary call and the continuous score separately, because the three tools compared
    there do not produce the call the same way: CRAB thresholds its probability at a cutoff fitted
    on training data, CPAT at the cutoff its authors' method gives, and CPC2 emits a label of its
    own with no documented cutoff. Only ``auc`` is free of that choice — it ranks the score — which
    is why the section leans on it to compare the three.

    Shared by step 7 and step 12 so that a difference between the tools is a difference between the
    tools, and never between two spellings of the same metric. ``labels=(0, 1)`` keeps the matrix
    2x2 for a species that has only one class, so the four counts always mean the same thing.

    On such a species both ``mcc`` and ``auc`` are NaN, because neither is defined without two
    classes. They must agree: a 0.0 would average into the per-species mean while the NaN beside it
    was skipped, and the section's three headline means would silently rest on different denominators.
    """
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=(0, 1)).ravel()
    negatives = (y == 0)
    both_classes = (y == 1).any() and negatives.any()
    return {
        "tp": int(tp), "fn": int(fn), "tn": int(tn), "fp": int(fp),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall_ncRNA": recall_score(y, pred, zero_division=0),
        "recall_coding": float((pred[negatives] == 0).mean()) if negatives.any() else float("nan"),
        "f1": f1_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred) if both_classes else float("nan"),
        "auc": roc_auc_score(y, score) if both_classes else float("nan"),
    }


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
