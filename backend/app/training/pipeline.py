"""Tune every model on the training split, refit with its best parameters, compare on the test split."""
import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from app.training.dataset import train_test_indices
from app.training.evaluation import BoosterBaseline, default_threshold, evaluate
from app.training.models import get_model_specs
from app.training.tuning import TuningResult, default_n_jobs, fit_best, oof_threshold, tune


# Cutoff of the authors' model, same value as main.NCRNA_THRESHOLD (not imported: main builds the API app).
AUTHORS_THRESHOLD = 0.546569037437439


@dataclass
class ComparisonResult:
    results: pd.DataFrame
    models: Dict[str, Any]
    tuning: Dict[str, TuningResult]
    config: Dict[str, Any]


def compare_models(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: Optional[np.ndarray] = None,
    model_names: Optional[List[str]] = None,
    test_size: float = 0.2,
    cv: int = 5,
    scoring: str = "f1",
    n_iter: Optional[int] = None,
    seed: int = 42,
    n_jobs: Optional[int] = None,
    min_f1: float = 0.95,
    stratify: bool = True,
    baseline_model: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
) -> ComparisonResult:
    """All models see the same split. The test set is never used for tuning.

    ``n_jobs=None`` uses every logical thread but 2. ``baseline_model`` is a pickled
    xgboost Booster (the authors' ``Bacteria.pkl``) scored on the same test set at
    their own cutoff; it was probably trained on these data, so read it as a reference.
    """
    n_jobs = default_n_jobs() if n_jobs is None else n_jobs
    train_idx, test_idx = train_test_indices(y, groups, test_size, seed, stratify)
    X_train, y_train = X.iloc[train_idx], y[train_idx]
    X_test, y_test = X.iloc[test_idx], y[test_idx]
    g_train = groups[train_idx] if groups is not None else None

    rows, models, tuning = [], {}, {}
    for name, spec in get_model_specs(seed, model_names).items():
        result = tune(spec, X_train, y_train, g_train, cv, scoring, n_iter, seed, n_jobs, min_f1, stratify)
        threshold = oof_threshold(spec, result.best_params, X_train, y_train, g_train, cv, seed, n_jobs, stratify)
        model = fit_best(spec, result.best_params, X_train, y_train, n_jobs)
        metrics = evaluate(model, X_test, y_test, threshold)
        at_default = evaluate(model, X_test, y_test)
        rows.append({
            "model": name, "best_params": result.best_params, f"cv_{scoring}": result.best_score,
            "threshold": threshold, "default_threshold": default_threshold(model), **metrics,
            **{f"{k}_default": at_default[k] for k in ("precision", "recall", "f1")},
            "grid_edges": result.edge_params, "grid_extended": result.extended,
        })
        models[name], tuning[name] = model, result

    if baseline_model is not None:
        baseline = BoosterBaseline(joblib.load(baseline_model))
        at_default = evaluate(baseline, X_test, y_test)
        rows.append({
            "model": "authors_baseline", "threshold": AUTHORS_THRESHOLD, "default_threshold": 0.5,
            **evaluate(baseline, X_test, y_test, AUTHORS_THRESHOLD),
            **{f"{k}_default": at_default[k] for k in ("precision", "recall", "f1")},
        })

    config = {
        "seed": seed, "n_jobs": n_jobs, "test_size": test_size, "cv": cv, "scoring": scoring, "n_iter": n_iter, "min_f1": min_f1, "stratify": stratify, "baseline_model": str(baseline_model) if baseline_model else None,
        "grouped_split": groups is not None,
        "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
        "train_class_counts": {int(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))},
        "test_class_counts": {int(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    comparison = ComparisonResult(pd.DataFrame(rows), models, tuning, config)
    if output_dir is not None:
        save_comparison(comparison, output_dir)
    return comparison


def save_comparison(comparison: ComparisonResult, output_dir: str | Path) -> None:
    out = Path(output_dir)
    (out / "models").mkdir(parents=True, exist_ok=True)
    comparison.results.to_csv(out / "results.csv", index=False)
    best = {n: t.best_params for n, t in comparison.tuning.items()}
    (out / "best_params.json").write_text(json.dumps(best, indent=2, default=str))
    (out / "run_config.json").write_text(json.dumps(comparison.config, indent=2))
    for name, model in comparison.models.items():
        joblib.dump(model, out / "models" / f"{name}.joblib")
        comparison.tuning[name].cv_results.to_csv(out / f"cv_results_{name}.csv", index=False)
    if "xgboost" in comparison.models:
        # Same format as backend/app/models/Bacteria.pkl: the API calls booster.predict(DMatrix).
        joblib.dump(comparison.models["xgboost"].get_booster(), out / "models" / "xgboost_booster.pkl")
