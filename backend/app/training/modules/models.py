"""Candidate models and their hyper-parameter search spaces.

Estimators run single-threaded; parallelism is applied by the search (``n_jobs``).
SVC has no ``probability=True``: it is slow and not needed, since AUC uses the
decision function (see ``evaluation.decision_scores``).
"""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from app.training import DEFAULT_SEED

MODEL_NAMES = ("xgboost", "random_forest", "svm")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: BaseEstimator
    param_grid: Dict[str, List[Any]]


def get_model_specs(
    seed: int = DEFAULT_SEED,
    names: Optional[List[str]] = None,
    class_balance: str = "none",
    pos_weight: Optional[float] = None,
) -> Dict[str, ModelSpec]:
    """Model specs, optionally re-weighted for an imbalanced run.

    ``class_balance`` is ``none`` (plain fit), ``auto`` (weight the minority class by
    ``pos_weight``) or ``tune`` (let the CV choose between 1 and ``pos_weight``).
    ``pos_weight`` is ``n_negative / n_positive``; it is required unless the mode is
    ``none``. Weighting is off by default so a balanced run stays reproducible.
    """
    if class_balance not in ("none", "auto", "tune"):
        raise ValueError(f"class_balance must be none, auto or tune; got {class_balance!r}")
    if class_balance != "none" and not pos_weight:
        raise ValueError(f"class_balance={class_balance} needs a positive pos_weight")

    specs = {
        "xgboost": ModelSpec(
            "xgboost",
            XGBClassifier(
                objective="binary:logistic", eval_metric="logloss",
                tree_method="hist", random_state=seed, n_jobs=1,
            ),
            {
                "max_depth": [3, 6, 9],
                "learning_rate": [0.05, 0.1, 0.3],
                "n_estimators": [100, 300],
                "subsample": [0.8, 1.0],
                "colsample_bytree": [0.8, 1.0],
            },
        ),
        "random_forest": ModelSpec(
            "random_forest",
            RandomForestClassifier(random_state=seed, n_jobs=1),
            {
                "n_estimators": [200, 500],
                "max_depth": [None, 10, 20],
                "min_samples_leaf": [1, 2, 5],
                "max_features": ["sqrt", 0.3],
            },
        ),
        "svm": ModelSpec(
            "svm",
            Pipeline([("scale", StandardScaler()), ("svc", SVC(kernel="rbf", random_state=seed))]),
            {"svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", 0.01, 0.1]},
        ),
    }
    if class_balance != "none":
        specs = {n: _balanced(spec, class_balance, float(pos_weight)) for n, spec in specs.items()}
    if names is None:
        return specs
    unknown = set(names) - set(specs)
    if unknown:
        raise ValueError(f"Unknown models {sorted(unknown)}; available: {list(MODEL_NAMES)}")
    return {n: specs[n] for n in names}


def _balanced(spec: ModelSpec, mode: str, pos_weight: float) -> ModelSpec:
    """Re-weight one spec. xgboost takes a numeric ``scale_pos_weight``; the sklearn
    models take ``class_weight`` dicts, since they accept no bare float."""
    if spec.name == "xgboost":
        key, off, on = "scale_pos_weight", 1.0, pos_weight
    else:
        key = "svc__class_weight" if spec.name == "svm" else "class_weight"
        off, on = None, {0: 1.0, 1: pos_weight}
    grid = dict(spec.param_grid)
    grid[key] = [off, on] if mode == "tune" else [on]
    return ModelSpec(spec.name, spec.estimator, grid)
