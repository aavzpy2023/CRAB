"""Audit probes for app/training. Read-only on the project: imports its functions, writes nothing."""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from app.training.dataset import (
    GROUP_COLUMN, build_table, sample_fasta_records, split_xy, train_test_indices,
)
from app.training.evaluation import evaluate
from app.training.models import get_model_specs
from app.training.pipeline import compare_models
from app.training.tuning import cutoffs_from_scores, make_folds, oof_thresholds, tune


def _synthetic(n_per_species=40, n_species=12, seed=0):
    """Separable table with a species column, so a grouped split has something to keep apart."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_species):
        for i in range(n_per_species):
            label = i % 2
            freqs = rng.dirichlet(np.ones(64) * (1.0 if label else 3.0))
            row = {"seq_id": f"s{s}_{i}", GROUP_COLUMN: f"species_{s}"}
            row.update(dict(zip([f"f{j}" for j in range(64)], freqs)))
            row["label"] = label
            rows.append(row)
    table = pd.DataFrame(rows)
    from app.training.dataset import FEATURE_COLUMNS
    table.columns = ["seq_id", GROUP_COLUMN] + FEATURE_COLUMNS + ["label"]
    return table


# --- Probe: split design -------------------------------------------------

def test_split_is_group_disjoint():
    table = _synthetic()
    X, y, groups = split_xy(table)
    tr, te = train_test_indices(y, groups, 0.2, 42, True)
    assert not (set(groups[tr]) & set(groups[te])), "a species appears in train and test"
    assert not (set(tr) & set(te)), "an index appears in both splits"


def test_cv_folds_are_group_disjoint():
    table = _synthetic()
    X, y, groups = split_xy(table)
    tr, _ = train_test_indices(y, groups, 0.2, 42, True)
    folds = make_folds(groups[tr], 5, 42, True)
    for inner_tr, inner_va in folds.split(np.zeros(len(tr)), y[tr], groups[tr]):
        assert not (set(groups[tr][inner_tr]) & set(groups[tr][inner_va])), "CV fold shares a species"


def test_one_missing_group_silently_disables_grouping():
    """A single unparsed header turns the whole run ungrouped: the leakage guard is all-or-nothing."""
    table = _synthetic()
    table.loc[0, GROUP_COLUMN] = None
    _, _, groups = split_xy(table)
    assert groups is None, "expected the documented all-or-nothing behaviour"


# --- Probe: separation (no test data in any fit) -------------------------

def test_tuning_never_sees_the_test_split(monkeypatch):
    """Spy on every fit: the union of rows reaching a fit must not touch the test indices."""
    table = _synthetic()
    X, y, groups = split_xy(table)
    tr, te = train_test_indices(y, groups, 0.2, 42, True)
    seen = set()

    from sklearn.base import BaseEstimator
    original = BaseEstimator.fit if hasattr(BaseEstimator, "fit") else None

    import xgboost
    real_fit = xgboost.XGBClassifier.fit

    def spy(self, Xf, yf, *a, **k):
        seen.update(np.asarray(Xf.index if hasattr(Xf, "index") else []).tolist())
        return real_fit(self, Xf, yf, *a, **k)

    monkeypatch.setattr(xgboost.XGBClassifier, "fit", spy)
    spec = get_model_specs(42, ["xgboost"])["xgboost"]
    small = {k: v[:1] for k, v in spec.param_grid.items()}
    from dataclasses import replace
    tune(replace(spec, param_grid=small), X.iloc[tr], y[tr], groups[tr], 3, "f1", None, 42, 1, 0.95, True)
    assert seen, "the spy caught no fit"
    assert not (seen & set(te.tolist())), "a test row reached a fit during tuning"


# --- Probe: cutoff definition (the bug that was fixed) -------------------

@pytest.mark.parametrize("prevalence", [0.5, 0.05, 0.005])
def test_cutoff_maximises_f1_at_any_prevalence(prevalence):
    """The returned cutoff must beat every other candidate, including at <1% positives."""
    rng = np.random.default_rng(7)
    n = 20000
    y = (rng.random(n) < prevalence).astype(int)
    scores = np.where(y == 1, rng.beta(8, 2, n), rng.beta(2, 8, n))
    cut = cutoffs_from_scores(y, scores)["f1"]
    best = f1_score(y, (scores > cut).astype(int))
    grid = np.quantile(scores, np.linspace(0.001, 0.999, 400))
    alternatives = max(f1_score(y, (scores > t).astype(int)) for t in grid)
    assert best >= alternatives - 1e-9, f"cutoff {cut} is beaten: {best} < {alternatives}"


def test_cutoff_is_consistent_with_strict_comparison():
    """`score > cutoff` must label exactly as `score >= curve threshold`."""
    from sklearn.metrics import precision_recall_curve
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 2000)
    scores = rng.random(2000)
    cut = cutoffs_from_scores(y, scores)["f1"]
    precision, recall, thresholds = precision_recall_curve(y, scores)
    p, r = precision[:-1], recall[:-1]
    f1s = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    t_star = thresholds[np.argmax(f1s)]
    np.testing.assert_array_equal((scores > cut).astype(int), (scores >= t_star).astype(int))


def test_youden_cutoff_matches_its_definition():
    from sklearn.metrics import roc_curve
    rng = np.random.default_rng(11)
    y = rng.integers(0, 2, 3000)
    scores = np.where(y == 1, rng.beta(6, 2, 3000), rng.beta(2, 6, 3000))
    cut = cutoffs_from_scores(y, scores)["youden"]
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    j = (tpr - fpr)[1:]
    pred = (scores > cut).astype(int)
    tpr_at = pred[y == 1].mean()
    fpr_at = pred[y == 0].mean()
    assert tpr_at - fpr_at >= j.max() - 1e-9


# --- Probe: sampling ------------------------------------------------------

def test_reservoir_sample_is_uniform_and_seeded(tmp_path):
    fasta = tmp_path / "x.fasta"
    fasta.write_bytes(b"".join(f">r{i}\nACGT\n".encode() for i in range(200)))
    a = sample_fasta_records(fasta, 20, 42)
    b = sample_fasta_records(fasta, 20, 42)
    assert a == b, "the same seed gave a different sample"
    assert a != sample_fasta_records(fasta, 20, 43), "two seeds gave the same sample"
    assert a.count(b">") == 20
    counts = np.zeros(200)
    for seed in range(400):
        for rec in sample_fasta_records(fasta, 20, seed).split(b">")[1:]:
            counts[int(rec.split(b"\n")[0][1:])] += 1
    expected = 400 * 20 / 200
    assert abs(counts.mean() - expected) < 1e-9
    # Uniform sampling: no record should be far off the expected count.
    assert counts.std() < 0.25 * expected, f"non-uniform: std {counts.std():.1f} vs mean {expected:.1f}"


def test_sample_returns_every_record_when_k_exceeds_the_file(tmp_path):
    fasta = tmp_path / "x.fasta"
    fasta.write_bytes(b"".join(f">r{i}\nACGT\n".encode() for i in range(10)))
    assert sample_fasta_records(fasta, 50, 1).count(b">") == 10


# --- Probe: determinism ---------------------------------------------------

def test_run_is_deterministic_under_a_fixed_seed():
    table = _synthetic(n_per_species=20, n_species=8)
    X, y, groups = split_xy(table)
    kw = dict(model_names=["xgboost"], test_size=0.25, cv=3, seed=42, n_jobs=1)
    a = compare_models(X, y, groups, **kw).results
    b = compare_models(X, y, groups, **kw).results
    pd.testing.assert_frame_equal(a, b)


# --- Probe: metric definition --------------------------------------------

def test_evaluate_uses_a_strict_threshold():
    class Stub:
        def predict_proba(self, X):
            s = np.array([0.2, 0.5, 0.8])
            return np.column_stack([1 - s, s])

    y = np.array([0, 0, 1])
    m = evaluate(Stub(), None, y, 0.5)
    # 0.5 must NOT be labelled positive: the comparison is score > threshold.
    assert m["precision"] == 1.0 and m["recall"] == 1.0


# --- Probe: class weighting derived only from train ----------------------

def test_pos_weight_comes_from_the_training_split_only():
    table = _synthetic(n_per_species=20, n_species=8)
    X, y, groups = split_xy(table)
    res = compare_models(X, y, groups, ["xgboost"], 0.25, 3, seed=42, n_jobs=1, class_balance="auto")
    tr, _ = train_test_indices(y, groups, 0.25, 42, True)
    n_pos = int((y[tr] == 1).sum())
    expected = (len(tr) - n_pos) / n_pos
    assert res.config["pos_weight"] == pytest.approx(round(expected, 4))
    whole = (len(y) - int(y.sum())) / int(y.sum())
    if abs(whole - expected) > 1e-9:
        assert res.config["pos_weight"] != pytest.approx(round(whole, 4))
