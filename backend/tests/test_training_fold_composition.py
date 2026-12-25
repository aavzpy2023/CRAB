"""Step 23: the fold table must describe the folds the model was actually trained on."""
import json

import pandas as pd
import pytest

from app.training.modules.dataset import GROUP_COLUMN, LABEL_COLUMN
from app.training.s23_fold_composition import (
    check_against_training, fold_metrics, fold_rows, load_labels, read_config, read_cutoffs)

SETTINGS = {"seed": 2027, "cv": 3, "test_size": 0.25, "stratify": True, "grouped_split": True}


@pytest.fixture
def data(tmp_path):
    """Twelve species, each with both classes, so every fold can hold some of each."""
    rows = [{LABEL_COLUMN: label, GROUP_COLUMN: f"Genus_species{i}"}
            for i in range(12) for label in (0,) * 8 + (1,) * 4]
    path = tmp_path / "table.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def built(data, **overrides):
    y, groups = load_labels(data)
    config = {**SETTINGS, **overrides}
    rows, splits, train_idx, test_idx = fold_rows(y, groups, config)
    return rows, splits, train_idx, test_idx


def test_every_sequence_of_a_species_falls_in_one_fold(data):
    rows, _, train_idx, _ = built(data)
    assert len(rows) == SETTINGS["cv"]
    assert sum(row["n_sequences"] for row in rows) == len(train_idx)
    assert sum(row["n_species"] for row in rows) == len(set(load_labels(data)[1][train_idx]))


def test_a_fold_counts_both_classes_and_its_largest_species(data):
    for row in built(data)[0]:
        assert row["n_ncRNA"] + row["n_coding"] == row["n_sequences"]
        assert row["n_species_both_classes"] == row["n_species"]  # every species here has both
        assert row["largest_species"] == 12


def test_the_test_partition_shares_no_species_with_training(data):
    _, _, train_idx, test_idx = built(data)
    _, groups = load_labels(data)
    assert set(groups[train_idx]) & set(groups[test_idx]) == set()


def test_folds_that_disagree_with_the_training_are_refused(data):
    rows = built(data)[0]
    recorded = [{"fold": row["fold"], "n_coding": row["n_coding"], "n_ncRNA": row["n_ncRNA"]} for row in rows]
    check_against_training(rows, {**SETTINGS, "cv_fold_class_counts": recorded})

    recorded[1]["n_ncRNA"] += 1
    with pytest.raises(SystemExit, match="these folds describe"):
        check_against_training(rows, {**SETTINGS, "cv_fold_class_counts": recorded})

    with pytest.raises(SystemExit, match="recorded 1 folds"):
        check_against_training(rows, {**SETTINGS, "cv_fold_class_counts": recorded[:1]})


def saved_oof(run, y_train, scores, model="xgboost"):
    import numpy as np

    (run / "oof").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(run / "oof" / f"{model}.npz", scores=np.asarray(scores, dtype="float32"),
                        y=np.asarray(y_train))


def test_each_fold_is_scored_by_a_model_that_never_saw_it(data, tmp_path):
    rows, splits, train_idx, _ = built(data)
    y, _ = load_labels(data)
    y_train = y[train_idx]
    run = tmp_path / "run"
    saved_oof(run, y_train, [0.9 if label else 0.1 for label in y_train])

    metrics = fold_metrics(run, y_train, splits, {"xgboost": 0.5})
    assert len(metrics) == len(splits)
    for row, composition in zip(metrics, rows):
        assert row["tp"] == composition["n_ncRNA"] and row["tn"] == composition["n_coding"]
        assert (row["fp"], row["fn"]) == (0, 0)
        assert row["f1"] == 1.0 and row["accuracy"] == 1.0


def test_probabilities_that_do_not_match_the_partition_are_refused(data, tmp_path):
    _, splits, train_idx, _ = built(data)
    y, _ = load_labels(data)
    y_train = y[train_idx]
    run = tmp_path / "run"

    saved_oof(run, y_train[:-1], [0.5] * (len(y_train) - 1))
    with pytest.raises(SystemExit, match="labels and this training partition has"):
        fold_metrics(run, y_train, splits, {"xgboost": 0.5})

    saved_oof(run, 1 - y_train, [0.5] * len(y_train))
    with pytest.raises(SystemExit, match="not those of this training partition"):
        fold_metrics(run, y_train, splits, {"xgboost": 0.5})


def test_out_of_fold_scores_without_a_cutoff_are_refused(data, tmp_path):
    _, splits, train_idx, _ = built(data)
    y, _ = load_labels(data)
    run = tmp_path / "run"
    saved_oof(run, y[train_idx], [0.5] * len(train_idx))
    with pytest.raises(SystemExit, match="no cutoff for xgboost"):
        fold_metrics(run, y[train_idx], splits, {})


def test_a_run_without_saved_probabilities_yields_no_metrics(data, tmp_path):
    _, splits, train_idx, _ = built(data)
    y, _ = load_labels(data)
    assert fold_metrics(tmp_path / "run", y[train_idx], splits, {}) == []


def test_the_cutoff_of_each_model_comes_from_the_results_table(tmp_path):
    assert read_cutoffs(tmp_path) == {}
    pd.DataFrame([{"model": "xgboost", "threshold": 0.4889},
                  {"model": "svm", "threshold": -0.0364}]).to_csv(tmp_path / "results.csv", index=False)
    assert read_cutoffs(tmp_path) == {"xgboost": 0.4889, "svm": -0.0364}


def test_a_run_that_was_not_grouped_by_species_is_refused(tmp_path):
    (tmp_path / "run_config.json").write_text(json.dumps({**SETTINGS, "grouped_split": False}))
    with pytest.raises(SystemExit, match="not split by species"):
        read_config(tmp_path)


def test_a_run_missing_a_setting_names_it(tmp_path):
    config = {key: value for key, value in SETTINGS.items() if key != "seed"}
    (tmp_path / "run_config.json").write_text(json.dumps({**config, "cv_fold_class_counts": []}))
    with pytest.raises(SystemExit, match="has no seed"):
        read_config(tmp_path)


def test_rows_without_a_species_are_refused(tmp_path):
    path = tmp_path / "table.csv"
    pd.DataFrame([{LABEL_COLUMN: 1, GROUP_COLUMN: None}]).to_csv(path, index=False)
    with pytest.raises(SystemExit, match="without a species"):
        load_labels(path)
