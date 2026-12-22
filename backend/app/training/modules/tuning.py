"""Hyper-parameter search (cross-validated) and refit with the best parameters."""
import os
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.model_selection import (
    GridSearchCV, GroupKFold, KFold, ParameterGrid, RandomizedSearchCV, StratifiedGroupKFold, StratifiedKFold,
    cross_val_predict,
)

from app.training import DEFAULT_SEED
from app.training.modules.models import ModelSpec


def make_folds(groups: Optional[np.ndarray], cv: int, seed: int, stratify: bool = True):
    if not stratify:
        return GroupKFold(n_splits=cv) if groups is not None else KFold(n_splits=cv, shuffle=True, random_state=seed)
    if groups is not None:
        return StratifiedGroupKFold(n_splits=cv, shuffle=True, random_state=seed)
    return StratifiedKFold(n_splits=cv, shuffle=True, random_state=seed)


def default_n_jobs(reserved: int = 2) -> int:
    """All logical threads minus ``reserved`` for the system (at least 1)."""
    return max(1, (os.cpu_count() or 1) - reserved)


@dataclass
class TuningResult:
    name: str
    best_params: Dict[str, Any]
    best_score: float
    scoring: str
    cv_results: pd.DataFrame
    edge_params: Dict[str, str] = field(default_factory=dict)  # param -> "lower"/"upper" edge of the grid
    extended: bool = False  # grid was widened once because the best sat on an edge below min_f1


def _search(
    spec: ModelSpec,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: Optional[np.ndarray] = None,
    cv: int = 5,
    scoring: str = "roc_auc",
    n_iter: Optional[int] = None,
    seed: int = DEFAULT_SEED,
    n_jobs: Optional[int] = None,
    stratify: bool = True,
) -> TuningResult:
    """Grid search, or random search of ``n_iter`` candidates when given.

    With ``groups`` the folds are stratified and group-disjoint. ``n_jobs=None`` uses
    ``default_n_jobs()``: the search parallelises over candidate x fold fits.
    """
    n_jobs = default_n_jobs() if n_jobs is None else n_jobs
    folds = make_folds(groups, cv, seed, stratify)
    common = dict(scoring=scoring, cv=folds, n_jobs=n_jobs, refit=False)
    if n_iter is None or n_iter >= len(ParameterGrid(spec.param_grid)):
        search = GridSearchCV(spec.estimator, spec.param_grid, **common)
    else:
        search = RandomizedSearchCV(
            spec.estimator, spec.param_grid, n_iter=n_iter, random_state=seed, **common
        )
    search.fit(X, y, groups=groups)
    return TuningResult(
        name=spec.name,
        best_params=dict(search.best_params_),
        best_score=float(search.best_score_),
        scoring=scoring,
        cv_results=pd.DataFrame(search.cv_results_),
    )


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def edge_params(grid: Dict[str, List[Any]], best: Dict[str, Any]) -> Dict[str, str]:
    """Numeric parameters whose best value is the smallest/largest of its grid."""
    edges = {}
    for name, values in grid.items():
        nums = [v for v in values if _is_number(v)]
        if len(nums) < 2 or not _is_number(best.get(name)):
            continue
        if best[name] == max(nums):
            edges[name] = "upper"
        elif best[name] == min(nums):
            edges[name] = "lower"
    return edges


def extend_grid(grid: Dict[str, List[Any]], edges: Dict[str, str]) -> Dict[str, List[Any]]:
    """One more value beyond each edge: double (upper) or halve (lower). Ints stay ints."""
    new = {k: list(v) for k, v in grid.items()}
    for name, side in edges.items():
        nums = [v for v in new[name] if _is_number(v)]
        edge = max(nums) if side == "upper" else min(nums)
        value = edge * 2 if side == "upper" else edge / 2
        if isinstance(edge, int):
            value = int(round(value))
            if value < 1 or value == edge:
                continue
        new[name].append(value)
    return new


def tune(
    spec: ModelSpec,
    X: pd.DataFrame,
    y: np.ndarray,
    groups: Optional[np.ndarray] = None,
    cv: int = 5,
    scoring: str = "f1",
    n_iter: Optional[int] = None,
    seed: int = DEFAULT_SEED,
    n_jobs: Optional[int] = None,
    min_f1: float = 0.95,
    stratify: bool = True,
) -> TuningResult:
    """Full search; if the best value sits on a grid edge and the CV score is below
    ``min_f1``, the grid is widened once (same rule for every model) and searched again.
    At or above ``min_f1`` the model is good enough and the grid is left as is.
    """
    result = _search(spec, X, y, groups, cv, scoring, n_iter, seed, n_jobs, stratify)
    result.edge_params = edge_params(spec.param_grid, result.best_params)
    if result.edge_params and result.best_score < min_f1:
        wider = replace(spec, param_grid=extend_grid(spec.param_grid, result.edge_params))
        edges = result.edge_params
        result = _search(wider, X, y, groups, cv, scoring, n_iter, seed, n_jobs, stratify)
        result.edge_params, result.extended = edges, True
    return result


def _plateau_cutoff(thresholds: np.ndarray, values: np.ndarray) -> float:
    """Middle threshold of the plateau where ``values`` is maximal, as a strict cutoff.

    scikit-learn's curve thresholds classify with ``score >= t``, while every comparison
    in this project is ``score > cutoff``; the float just below t is the one value for
    which the two agree exactly.
    """
    best = np.flatnonzero(values >= values.max() - 1e-12)
    return float(np.nextafter(thresholds[best[len(best) // 2]], -np.inf))


def cutoffs_from_scores(y: np.ndarray, scores: np.ndarray) -> Dict[str, float]:
    """``f1`` (maximises F1) and ``youden`` (maximises sensitivity + specificity - 1).

    Both come from the exact curves, which carry a threshold at every score where the
    counts change, so the optimum is found and not approximated. A candidate grid must
    not be used here: drawn from quantiles it cannot reach the decision region at all
    when the positive class is rarer than the grid's top quantile.
    """
    from sklearn.metrics import precision_recall_curve, roc_curve

    precision, recall, pr_thresholds = precision_recall_curve(y, scores)
    precision, recall = precision[:-1], recall[:-1]  # the last point has no threshold
    denominator = precision + recall
    f1 = np.divide(2 * precision * recall, denominator,
                   out=np.zeros_like(denominator), where=denominator > 0)

    fpr, tpr, roc_thresholds = roc_curve(y, scores, drop_intermediate=False)
    return {
        "f1": _plateau_cutoff(pr_thresholds, f1),
        # roc_curve prefixes a guard threshold above every score; it predicts nothing.
        "youden": _plateau_cutoff(roc_thresholds[1:], (tpr - fpr)[1:]),
    }


def oof_thresholds(
    spec: ModelSpec, best_params: Dict[str, Any], X: pd.DataFrame, y: np.ndarray,
    groups: Optional[np.ndarray] = None, cv: int = 5, seed: int = DEFAULT_SEED, n_jobs: Optional[int] = None,
    stratify: bool = True, return_scores: bool = False,
) -> Dict[str, float]:
    """Cutoffs from out-of-fold predictions of the training set; see ``cutoffs_from_scores``.

    Uses P(ncRNA) when the model has predict_proba, else the SVM margin (same scale as
    ``evaluation.decision_scores``). With ``return_scores`` the out-of-fold scores come
    back under ``scores``, so a cutoff can be re-derived later without refitting.
    """
    n_jobs = default_n_jobs() if n_jobs is None else n_jobs
    model = clone(spec.estimator).set_params(**best_params)
    method = "predict_proba" if hasattr(model, "predict_proba") else "decision_function"
    scores = cross_val_predict(
        model, X, y, cv=make_folds(groups, cv, seed, stratify), groups=groups, method=method, n_jobs=n_jobs,
    )
    if method == "predict_proba":
        scores = scores[:, 1]
    cutoffs = cutoffs_from_scores(y, scores)
    if return_scores:
        cutoffs["scores"] = scores
    return cutoffs


def oof_threshold(*args, **kwargs) -> float:
    """F1-maximising out-of-fold cutoff; see ``oof_thresholds``."""
    return oof_thresholds(*args, **kwargs)["f1"]


def fit_best(
    spec: ModelSpec, best_params: Dict[str, Any], X: pd.DataFrame, y: np.ndarray,
    n_jobs: Optional[int] = None,
) -> BaseEstimator:
    """Fits a fresh copy of the estimator with ``best_params`` on (X, y).

    The final fit is a single job, so models that are multi-threaded internally
    (XGBoost, Random Forest) get ``n_jobs`` threads here.
    """
    model = clone(spec.estimator).set_params(**best_params)
    if "n_jobs" in model.get_params():
        model.set_params(n_jobs=default_n_jobs() if n_jobs is None else n_jobs)
    return model.fit(X, y)
