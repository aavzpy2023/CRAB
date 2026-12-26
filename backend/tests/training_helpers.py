"""Synthetic data and light model specs shared by the training tests."""
import dataclasses

import numpy as np
import pandas as pd

from app.training.modules.dataset import FEATURE_COLUMNS, GROUP_COLUMN, ID_COLUMN, LABEL_COLUMN
from app.training.modules.models import get_model_specs

_BASES = np.array(list("ACGT"))


def synthetic_table(n_per_class: int = 60, seed: int = 0, n_groups: int = 12) -> pd.DataFrame:
    """Two separable classes: class 1 is uniform, class 0 concentrates on few codons."""
    rng = np.random.default_rng(seed)
    alpha0 = np.full(64, 0.2)
    alpha0[:8] = 8.0
    rows = []
    for label, alpha in ((0, alpha0), (1, np.full(64, 1.0))):
        freqs = rng.dirichlet(alpha, size=n_per_class)
        for i, f in enumerate(freqs):
            row = {ID_COLUMN: f"seq_{label}_{i}", LABEL_COLUMN: label, GROUP_COLUMN: f"sp{i % n_groups}"}
            row.update(zip(FEATURE_COLUMNS, f))
            rows.append(row)
    return pd.DataFrame(rows)


def synthetic_fasta(n: int, label: int, seed: int = 0, n_groups: int = 12) -> bytes:
    """Class 0: ATG-rich codons without stops; class 1: random bases."""
    rng = np.random.default_rng(seed + label)
    lines = []
    for i in range(n):
        if label == 0:
            codons = rng.choice(["ATG", "GCT", "GAA", "AAA", "CTG"], size=rng.integers(30, 60))
            seq = "".join(codons)
        else:
            seq = "".join(rng.choice(_BASES, size=rng.integers(90, 180)))
        lines.append(f">ENSB:id{label}{i}|Species{i % n_groups}_gca_1.fa\n{seq}\n")
    return "".join(lines).encode()


def light_specs(seed: int = 42, names=None, class_balance="none", pos_weight=None):
    """Same estimators as production, with 2-candidate grids so tests stay fast.

    Keeps whatever key the class weighting added, so the balanced path is still exercised.
    """
    light_grids = {
        "xgboost": {"max_depth": [2, 3], "n_estimators": [20]},
        "random_forest": {"n_estimators": [20], "max_depth": [3, None]},
        "svm": {"svc__C": [1, 10]},
        "logistic": {"logreg__C": [1]},
    }
    specs = get_model_specs(seed, names, class_balance, pos_weight)
    out = {}
    for n, s in specs.items():
        grid = dict(light_grids[n])
        grid.update({k: v for k, v in s.param_grid.items() if "class_weight" in k or k == "scale_pos_weight"})
        out[n] = dataclasses.replace(s, param_grid=grid)
    return out
