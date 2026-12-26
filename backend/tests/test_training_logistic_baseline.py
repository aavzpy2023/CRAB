"""Step 27 — the linear baseline, and the guards that keep it comparable with Table 1.

Two things can make this step lie. The first is fitting the baseline on other rows or another split
than the three compared learners saw, which would put an incomparable number in the same table; the
step refuses unless the rebuilt table's fingerprint and fold composition match what the phase
recorded, and that refusal is what most of these tests exercise. The second is quieter: adding a
fourth model to the default set would change what every other step and the CLI compare, and the run
of record was produced with three.
"""
import json

import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.training.modules.dataset import fold_class_counts, prepare_table, split_xy, train_test_indices
from app.training.modules.models import EXTRA_MODEL_NAMES, MODEL_NAMES, get_model_specs
from app.training.modules.pipeline import data_fingerprint
from app.training.s27_logistic_baseline import METRICS, MODEL, check_same_data, sources, summarise
from tests.training_helpers import synthetic_fasta


# --- The spec, and what it must not change ------------------------------------------------------

def test_the_default_set_is_still_the_three_the_study_compared():
    """The run of record was produced with these three. A fourth in the default set would silently
    change what s04, s06 and the CLI tune and fit."""
    assert set(get_model_specs()) == set(MODEL_NAMES) == {"xgboost", "random_forest", "svm"}
    assert MODEL in EXTRA_MODEL_NAMES and MODEL not in MODEL_NAMES


def test_the_logistic_spec_scales_its_features_and_searches_one_penalty():
    spec = get_model_specs(names=[MODEL])[MODEL]
    assert isinstance(spec.estimator, Pipeline)
    assert [name for name, _ in spec.estimator.steps] == ["scale", "logreg"]
    assert isinstance(spec.estimator.named_steps["logreg"], LogisticRegression)
    assert list(spec.param_grid) == ["logreg__C"], "a wider grid turns the baseline into a competitor"


def test_the_logistic_spec_takes_its_class_weight_through_the_pipeline_step():
    """A bare ``class_weight`` would be rejected by the Pipeline, so the key needs its prefix."""
    spec = get_model_specs(names=[MODEL], class_balance="auto", pos_weight=140.0)[MODEL]
    assert spec.param_grid["logreg__class_weight"] == [{0: 1.0, 1: 140.0}]


def test_an_unknown_model_names_every_available_one():
    with pytest.raises(ValueError, match=MODEL):
        get_model_specs(names=["nonesuch"])


# --- The guards --------------------------------------------------------------------------------

def test_a_table_that_is_not_the_phases_table_is_refused():
    config = {"fingerprint": {"data_sha256": "aaaa", "train_idx_sha256": "bbbb"}}
    with pytest.raises(SystemExit, match="does not match"):
        check_same_data("run", config, {"data_sha256": "cccc", "train_idx_sha256": "bbbb"})


def test_the_same_split_on_the_same_rows_passes():
    fingerprint = {"data_sha256": "aaaa", "train_idx_sha256": "bbbb"}
    check_same_data("run", {"fingerprint": dict(fingerprint)}, fingerprint)


def test_a_phase_that_recorded_no_fingerprint_is_not_blocked():
    """Older phases carry none. Nothing can be verified, so nothing is claimed; the fold
    composition check still has to pass."""
    check_same_data("run", {}, {"data_sha256": "aaaa", "train_idx_sha256": "bbbb"})


def test_a_phase_that_recorded_no_fasta_says_so(tmp_path):
    with pytest.raises(SystemExit, match="recorded no"):
        sources(tmp_path, {"cli_args": {}}, _Args())


def test_the_fasta_of_the_command_line_wins_over_the_recorded_one(tmp_path):
    coding, ncrna = tmp_path / "c.fa", tmp_path / "n.fa"
    coding.write_bytes(synthetic_fasta(4, 0))
    ncrna.write_bytes(synthetic_fasta(4, 1))
    fasta, exclude, provenance = sources(
        tmp_path, {"cli_args": {"coding_protein": "nowhere.fa", "ncRNA": "nowhere.fa"}},
        _Args(coding_protein=str(coding), ncRNA=str(ncrna)))
    assert set(fasta) == {"coding_protein", "ncRNA"} and exclude == frozenset()
    assert set(provenance["fasta_sha256"]) == {"coding_protein", "ncRNA"}


def test_the_payload_is_ordered_ncrna_first(tmp_path):
    """``build_table`` appends rows in payload order, so that order is part of the table's identity.
    Coding first gives the same sequences a different row order, a different fingerprint and
    different folds — which is how this was found: the step refused its own phase."""
    coding, ncrna = tmp_path / "c.fa", tmp_path / "n.fa"
    coding.write_bytes(synthetic_fasta(4, 0))
    ncrna.write_bytes(synthetic_fasta(4, 1))
    fasta, _, _ = sources(tmp_path, {}, _Args(coding_protein=str(coding), ncRNA=str(ncrna)))
    assert list(fasta) == ["ncRNA", "coding_protein"], "the order the CLI builds the payload in"


# --- The summary -------------------------------------------------------------------------------

def test_the_summary_gives_a_mean_and_a_spread_for_every_metric_of_table_1():
    folds = pd.DataFrame([{"model": MODEL, "fold": fold, **{m: 0.9 + fold / 100 for m in METRICS}}
                          for fold in range(5)])
    summary = summarise(folds)
    assert list(summary.columns) == [(m, agg) for m in METRICS for agg in ("mean", "std")]
    assert summary.loc[MODEL, ("f1", "mean")] == pytest.approx(0.92)
    assert summary.loc[MODEL, ("f1", "std")] > 0


# --- End to end on a synthetic phase -------------------------------------------------------------

class _Args:
    """The two file arguments ``sources`` reads, defaulting to absent as argparse leaves them."""

    def __init__(self, coding_protein=None, ncRNA=None, exclude_file=None):
        self.coding_protein, self.ncRNA, self.exclude_file = coding_protein, ncRNA, exclude_file


def _phase(tmp_path, cv=3, seed=7):
    """A finished phase folder, with exactly the settings and fingerprint step 27 verifies."""
    coding, ncrna = tmp_path / "coding.fa", tmp_path / "ncrna.fa"
    coding.write_bytes(synthetic_fasta(40, 0, seed=seed))
    ncrna.write_bytes(synthetic_fasta(40, 1, seed=seed))
    # ncRNA first, as the CLI builds the payload and as the step rebuilds it; see sources().
    table, _ = prepare_table(None, {"ncRNA": ncrna.read_bytes(), "coding_protein": coding.read_bytes()})
    X, y, groups = split_xy(table)
    train_idx, _ = train_test_indices(y, groups, 0.2, seed, True)
    phase = tmp_path / "balanced_fit"
    phase.mkdir()
    (phase / "run_config.json").write_text(json.dumps({
        "seed": seed, "cv": cv, "test_size": 0.2, "stratify": True, "scoring": "f1",
        "class_balance": "none", "min_f1": 0.0, "grouped_split": True,
        "cv_fold_class_counts": fold_class_counts(y[train_idx], groups[train_idx], cv, seed, True),
        "fingerprint": data_fingerprint(X, y, groups, train_idx),
        "cli_args": {"coding_protein": str(coding), "ncRNA": str(ncrna)},
    }))
    return phase


def test_the_baseline_runs_the_same_protocol_and_reports_a_spread_over_the_folds(tmp_path, monkeypatch):
    from app.training import s27_logistic_baseline as step

    monkeypatch.setattr(step, "require_backend_cwd", lambda: None)
    monkeypatch.setattr(step, "check_packages", lambda: None)
    phase = _phase(tmp_path)
    out = tmp_path / "out"

    assert step.main(["--run", str(phase), "--out", str(out), "--jobs", "1"]) == 0

    folds = pd.read_csv(out / "logistic_fold_metrics.csv")
    assert set(folds["model"]) == {MODEL}
    assert len(folds) == 3, "one row per validation fold, as Table 1's spread is computed"
    assert (out / "table1_with_logistic.csv").is_file()

    meta = json.loads((out / "logistic_baseline_meta.json").read_text())
    assert meta["model"] == MODEL and meta["matched_phase"] == str(phase)
    assert meta["fold_composition_agrees"] is True
    assert set(meta["out_of_fold"]) == set(METRICS)
    assert 0.5 <= meta["roc_auc_out_of_fold"] <= 1.0, "Section 3.2 compares the learners on this one"
    assert 0.0 <= meta["out_of_fold"]["f1"]["mean"] <= 1.0
    assert list(meta["best_params"]) == ["logreg__C"]


def test_a_phase_whose_folds_do_not_match_stops_the_step(tmp_path, monkeypatch):
    """The fold composition is checked before anything is fitted: a run described by other folds
    would put a number in Table 1 that no fold of this study produced."""
    from app.training import s27_logistic_baseline as step

    monkeypatch.setattr(step, "require_backend_cwd", lambda: None)
    monkeypatch.setattr(step, "check_packages", lambda: None)
    phase = _phase(tmp_path)
    config = json.loads((phase / "run_config.json").read_text())
    config["cv_fold_class_counts"][0]["n_ncRNA"] += 1
    (phase / "run_config.json").write_text(json.dumps(config))

    with pytest.raises(SystemExit, match="ncRNA"):
        step.main(["--run", str(phase), "--out", str(tmp_path / "out2"), "--jobs", "1"])


def test_the_baseline_is_fitted_on_the_phases_own_settings_and_split(tmp_path, monkeypatch):
    from app.training import s27_logistic_baseline as step

    monkeypatch.setattr(step, "require_backend_cwd", lambda: None)
    monkeypatch.setattr(step, "check_packages", lambda: None)
    phase = _phase(tmp_path)
    out = tmp_path / "out3"
    step.main(["--run", str(phase), "--out", str(out), "--jobs", "1"])

    config = json.loads((phase / "run_config.json").read_text())
    written = json.loads((out / "run_config.json").read_text())
    meta = json.loads((out / "logistic_baseline_meta.json").read_text())
    assert written["n_test"] == meta["partitions"]["test"]
    assert (written["seed"], written["cv"], written["test_size"], written["stratify"]) == (
        config["seed"], config["cv"], config["test_size"], config["stratify"])
    assert written["fingerprint"] == config["fingerprint"], "same rows, same order, same split"
    assert written["baseline_for"] == str(phase)
