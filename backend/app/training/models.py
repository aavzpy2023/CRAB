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

MODEL_NAMES = ("xgboost", "random_forest", "svm")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    estimator: BaseEstimator
    param_grid: Dict[str, List[Any]]


def get_model_specs(seed: int = 42, names: Optional[List[str]] = None) -> Dict[str, ModelSpec]:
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
    if names is None:
        return specs
    unknown = set(names) - set(specs)
    if unknown:
        raise ValueError(f"Unknown models {sorted(unknown)}; available: {list(MODEL_NAMES)}")
    return {n: specs[n] for n in names}
