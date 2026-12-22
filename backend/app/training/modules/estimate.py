"""Run-time estimate: counts the sequences and extrapolates measured fit times.

One fit of each model is timed at a few small sizes; a power law ``t = a * n**b`` is fitted
on those points and evaluated at the size of a CV fit and of the final fit. The result is a
rough range, not a promise: it ignores class imbalance and memory effects.
"""
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import ParameterGrid

from app.training import DEFAULT_SEED
from app.training.modules.dataset import FEATURE_COLUMNS, LABEL_COLUMN
from app.training.modules.models import get_model_specs
from app.training.modules.tuning import default_n_jobs

SVC_CACHE_MB = 200  # sklearn SVC default cache_size, per worker


def count_fasta_records(path: str | Path) -> int:
    """Number of records (header lines) without loading the file in memory."""
    with open(path, "rb") as handle:
        return sum(1 for line in handle if line.startswith(b">"))


def _balanced_sample(table: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    per_class = max(1, n // 2)
    parts = [table[table[LABEL_COLUMN] == c] for c in (0, 1)]
    return pd.concat([p.sample(min(len(p), per_class), random_state=seed) for p in parts])


def _candidates(grid: Dict, k: int = 3) -> List[Dict]:
    """First, middle and last candidates of the grid: they span cheap and expensive settings."""
    params = list(ParameterGrid(grid))
    if len(params) <= k:
        return params
    return [params[0], params[len(params) // 2], params[-1]]


def measure_fit_times(
    table: pd.DataFrame, model_names: List[str], sizes: List[int], seed: int = DEFAULT_SEED, max_fit_s: float = 60.0,
) -> Dict[str, Dict[int, float]]:
    """Mean single-thread fit time (s) per model and size; stops growing a model past ``max_fit_s``."""
    times: Dict[str, Dict[int, float]] = {}
    for name, spec in get_model_specs(seed, model_names).items():
        times[name] = {}
        for n in sizes:
            if n > len(table):
                break
            sample = _balanced_sample(table, n, seed)
            X, y = sample[FEATURE_COLUMNS], sample[LABEL_COLUMN].to_numpy()
            elapsed = []
            for params in _candidates(spec.param_grid):
                model = clone(spec.estimator).set_params(**params)
                if "n_jobs" in model.get_params():
                    model.set_params(n_jobs=1)
                start = time.perf_counter()
                model.fit(X, y)
                elapsed.append(time.perf_counter() - start)
            times[name][len(sample)] = float(np.mean(elapsed))
            if times[name][len(sample)] > max_fit_s:
                break
    return times


def fit_power_law(points: Dict[int, float]):
    """(a, b) of t = a * n**b from at least two points; None if it cannot be fitted."""
    if len(points) < 2:
        return None
    n = np.log(np.array(list(points)))
    t = np.log(np.maximum(np.array(list(points.values())), 1e-4))
    b, log_a = np.polyfit(n, t, 1)
    return float(np.exp(log_a)), float(max(b, 0.5))


def estimate(
    times: Dict[str, Dict[int, float]], total_rows: int, cv: int = 5, test_size: float = 0.2,
    n_iter: Optional[int] = None, n_jobs: Optional[int] = None, seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """One row per model: fitted exponent, fits to run, CPU hours and a wall-clock range."""
    n_jobs = default_n_jobs() if n_jobs is None else n_jobs
    n_train = int(total_rows * (1 - test_size))
    n_cv = int(n_train * (1 - 1 / cv))
    rows = []
    for name, points in times.items():
        law = fit_power_law(points)
        grid = len(ParameterGrid(get_model_specs(seed, [name])[name].param_grid))
        candidates = grid if n_iter is None else min(grid, n_iter)
        if law is None:
            rows.append({"model": name, "note": "not enough measurements"})
            continue
        a, b = law
        t_cv, t_final = a * n_cv**b, a * n_train**b
        tasks = candidates * cv + cv  # search fits + out-of-fold fits for the threshold
        cpu = tasks * t_cv + t_final
        low = cpu / n_jobs + t_final / (n_jobs if name != "svm" else 1)
        high = math.ceil(tasks / n_jobs) * t_cv + t_final / (n_jobs if name != "svm" else 1)
        rows.append({
            "model": name, "exponent": round(b, 2), "fit_s_cv": round(t_cv, 1), "fits": tasks,
            "cpu_hours": round(cpu / 3600, 2), "wall_hours_min": round(low / 3600, 2),
            "wall_hours_max": round(max(high, low) / 3600, 2),
            "ram_gb": round(SVC_CACHE_MB * n_jobs / 1024, 1) if name == "svm" else np.nan,
        })
    return pd.DataFrame(rows)
