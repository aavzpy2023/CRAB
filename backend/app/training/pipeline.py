"""Tune every model on the training split, refit with its best parameters, compare on the test split."""
import json
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from app.training.dataset import fold_class_counts, species_report, train_test_indices
from app.training.evaluation import (
    decision_scores, default_threshold, evaluate, per_species_metrics,
)
from app.training.models import get_model_specs
from app.training.tuning import TuningResult, default_n_jobs, fit_best, oof_thresholds, tune
from app.utils.model_loader import write_metadata


# Cutoff of the authors' model, same value as main.NCRNA_THRESHOLD (not imported: main builds the API app).


@dataclass
class ComparisonResult:
    results: pd.DataFrame
    models: Dict[str, Any]
    tuning: Dict[str, TuningResult]
    config: Dict[str, Any]
    per_species: Dict[str, pd.DataFrame] = field(default_factory=dict)
    species_counts: Optional[pd.DataFrame] = None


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
    min_species_n: int = 10,
    class_balance: str = "none",
    output_dir: Optional[str | Path] = None,
) -> ComparisonResult:
    """All models see the same split. The test set is never used for tuning.

    ``n_jobs=None`` uses every logical thread but 2.
    """
    n_jobs = default_n_jobs() if n_jobs is None else n_jobs
    train_idx, test_idx = train_test_indices(y, groups, test_size, seed, stratify)
    X_train, y_train = X.iloc[train_idx], y[train_idx]
    X_test, y_test = X.iloc[test_idx], y[test_idx]
    g_train = groups[train_idx] if groups is not None else None
    g_test = groups[test_idx] if groups is not None else None
    species_summary, species_counts = species_report(y, groups, min_species_n)
    fold_counts = fold_class_counts(y_train, g_train, cv, seed, stratify)
    per_species: Dict[str, pd.DataFrame] = {}

    def add_per_species(name, model, threshold):
        if g_test is not None:
            pred = (decision_scores(model, X_test) > threshold).astype(int)
            per_species[name] = per_species_metrics(y_test, pred, g_test, min_species_n)

    n_pos = int((y_train == 1).sum())
    pos_weight = (len(y_train) - n_pos) / n_pos if n_pos else None

    rows, models, tuning = [], {}, {}
    for name, spec in get_model_specs(seed, model_names, class_balance, pos_weight).items():
        result = tune(spec, X_train, y_train, g_train, cv, scoring, n_iter, seed, n_jobs, min_f1, stratify)
        cutoffs = oof_thresholds(spec, result.best_params, X_train, y_train, g_train, cv, seed, n_jobs, stratify,
                                 return_scores=output_dir is not None)
        threshold = cutoffs["f1"]
        if output_dir is not None:
            _save_oof_scores(output_dir, name, cutoffs.pop("scores"), y_train)
        model = fit_best(spec, result.best_params, X_train, y_train, n_jobs)
        metrics = evaluate(model, X_test, y_test, threshold)
        at_default = evaluate(model, X_test, y_test)
        at_youden = evaluate(model, X_test, y_test, cutoffs["youden"])
        rows.append({
            "model": name, "best_params": result.best_params, f"cv_{scoring}": result.best_score,
            "threshold": threshold, "threshold_youden": cutoffs["youden"], "default_threshold": default_threshold(model), **metrics,
            **{f"{k}_default": at_default[k] for k in ("precision", "recall", "f1")},
            **{f"{k}_youden": at_youden[k] for k in ("precision", "recall", "f1")},
            "grid_edges": result.edge_params, "grid_extended": result.extended,
        })
        add_per_species(name, model, threshold)
        models[name], tuning[name] = model, result
        if output_dir is not None:
            _save_model(output_dir, name, model, result, threshold, seed)
            _save_partial(output_dir, rows, per_species)

    config = {
        "seed": seed, "n_jobs": n_jobs, "test_size": test_size, "cv": cv, "scoring": scoring, "n_iter": n_iter, "min_f1": min_f1, "min_species_n": min_species_n, "species_summary": species_summary, "cv_fold_class_counts": fold_counts, "stratify": stratify,
        "class_balance": class_balance, "pos_weight": round(pos_weight, 4) if pos_weight else None,
        "parse_stats": getattr(X, "attrs", {}).get("parse_stats"),
        "provenance": getattr(X, "attrs", {}).get("provenance"),
        "grouped_split": groups is not None,
        "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
        "train_class_counts": {int(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))},
        "test_class_counts": {int(k): int(v) for k, v in zip(*np.unique(y_test, return_counts=True))},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "xgboost": xgboost.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    comparison = ComparisonResult(pd.DataFrame(rows), models, tuning, config, per_species, species_counts)
    if output_dir is not None:
        save_comparison(comparison, output_dir)
    return comparison


def _save_model(output_dir, name: str, model, tuning: TuningResult, threshold: float, seed: int) -> None:
    """Writes one finished model right away, so a crash later in the run loses nothing.

    Each file gets the sidecar the API reads, so a model can never be deployed
    without the cutoff it was evaluated at.
    """
    out = Path(output_dir)
    (out / "models").mkdir(parents=True, exist_ok=True)
    meta = dict(
        positive_class="ncRNA", score="P(ncRNA), raw model output",
        features="64 codon relative frequencies, AAA..TTT", model=name, seed=seed,
        source=f"app/training run {out.name}; cutoff maximises F1 on out-of-fold train predictions",
    )
    joblib.dump(model, out / "models" / f"{name}.joblib")
    write_metadata(out / "models" / f"{name}.joblib", threshold, **meta)
    tuning.cv_results.to_csv(out / f"cv_results_{name}.csv", index=False)
    if name == "xgboost":
        # Same format as backend/app/models/Bacteria.pkl: the API calls booster.predict(DMatrix).
        joblib.dump(model.get_booster(), out / "models" / "xgboost_booster.pkl")
        write_metadata(out / "models" / "xgboost_booster.pkl", threshold, **meta)


def _save_oof_scores(output_dir, name: str, scores: np.ndarray, y_train: np.ndarray) -> None:
    """Out-of-fold scores and their labels, so a cutoff can be re-derived without refitting.

    Recomputing them costs a full cross_val_predict, which on millions of rows is the most
    expensive part of the run after the search itself.
    """
    out = Path(output_dir)
    (out / "oof").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "oof" / f"{name}.npz", scores=scores, y=y_train)


def _save_partial(output_dir, rows, per_species) -> None:
    out = Path(output_dir)
    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    for name, table in per_species.items():
        table.to_csv(out / f"per_species_{name}.csv", index=False)


def save_comparison(comparison: ComparisonResult, output_dir: str | Path) -> None:
    out = Path(output_dir)
    (out / "models").mkdir(parents=True, exist_ok=True)
    comparison.results.to_csv(out / "results.csv", index=False)
    best = {n: t.best_params for n, t in comparison.tuning.items()}
    (out / "best_params.json").write_text(json.dumps(best, indent=2, default=str))
    (out / "run_config.json").write_text(json.dumps(comparison.config, indent=2))
    if comparison.species_counts is not None:
        comparison.species_counts.to_csv(out / "species_counts.csv", index=False)
    for name, table in comparison.per_species.items():
        table.to_csv(out / f"per_species_{name}.csv", index=False)
    cutoffs = comparison.results.set_index("model")["threshold"]
    seed = comparison.config.get("seed", 42)
    for name, model in comparison.models.items():
        _save_model(out, name, model, comparison.tuning[name], float(cutoffs[name]), seed)
