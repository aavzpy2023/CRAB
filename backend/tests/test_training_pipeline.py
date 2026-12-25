import json

import joblib
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

import app.training.modules.pipeline as pipeline
from app.training.modules.cli import main
from app.training.modules.dataset import FEATURE_COLUMNS, GROUP_COLUMN, split_xy
from tests.training_helpers import light_specs, synthetic_fasta, synthetic_table


@pytest.fixture(autouse=True)
def fast_specs(monkeypatch):
    monkeypatch.setattr(pipeline, "get_model_specs", light_specs)


@pytest.fixture(scope="module")
def data():
    return split_xy(synthetic_table(n_per_class=80, seed=1))


def test_compare_models_reports_the_three_models(data):
    X, y, groups = data
    result = pipeline.compare_models(X, y, groups, cv=3, seed=0)
    assert set(result.results["model"]) == {"xgboost", "random_forest", "svm"}
    assert (result.results["roc_auc"] > 0.9).all()
    assert result.config["grouped_split"] is True
    assert result.config["n_train"] + result.config["n_test"] == len(y)


def test_tuning_never_sees_the_test_split(data, monkeypatch):
    X, y, groups = data
    seen = []
    real_tune = pipeline.tune

    def spy(spec, X_train, y_train, *args, **kwargs):
        seen.append(X_train.index)
        return real_tune(spec, X_train, y_train, *args, **kwargs)

    monkeypatch.setattr(pipeline, "tune", spy)
    result = pipeline.compare_models(X, y, groups, model_names=["xgboost"], cv=3, seed=0)
    train_idx, test_idx = pipeline.train_test_indices(y, groups, 0.2, 0)
    assert set(seen[0]) == set(train_idx)
    assert set(seen[0]).isdisjoint(test_idx)
    assert result.config["n_test"] == len(test_idx)


def test_same_seed_gives_identical_results(data):
    X, y, groups = data
    a = pipeline.compare_models(X, y, groups, model_names=["random_forest", "xgboost"], cv=3, seed=9)
    b = pipeline.compare_models(X, y, groups, model_names=["random_forest", "xgboost"], cv=3, seed=9)
    pd.testing.assert_frame_equal(a.results, b.results)


def test_saved_outputs_and_booster_are_compatible_with_the_api(data, tmp_path):
    X, y, groups = data
    result = pipeline.compare_models(X, y, groups, cv=3, seed=0, output_dir=tmp_path)
    for name in ("results.csv", "best_params.json", "run_config.json", "cv_results_svm.csv"):
        assert (tmp_path / name).is_file()
    assert json.loads((tmp_path / "run_config.json").read_text())["seed"] == 0
    for name in ("xgboost", "random_forest", "svm"):
        assert (tmp_path / "models" / f"{name}.joblib").is_file()

    booster = joblib.load(tmp_path / "models" / "xgboost_booster.pkl")
    assert booster.feature_names == FEATURE_COLUMNS
    # The API runs model.predict(DMatrix) and reads P(ncRNA) from the output.
    api_probs = booster.predict(xgb.DMatrix(X))
    np.testing.assert_allclose(api_probs, result.models["xgboost"].predict_proba(X)[:, 1], rtol=1e-5)


def test_cli_end_to_end_from_fasta(tmp_path, capsys):
    (tmp_path / "coding.fa").write_bytes(synthetic_fasta(40, 0))
    (tmp_path / "ncrna.fa").write_bytes(synthetic_fasta(40, 1))
    table_path = tmp_path / "table.csv"
    assert main(["build-table", "--coding_protein", str(tmp_path / "coding.fa"),
                 "--ncRNA", str(tmp_path / "ncrna.fa"), "--out", str(table_path)]) == 0
    table = pd.read_csv(table_path)
    assert len(table) == 80 and GROUP_COLUMN in table.columns

    out = tmp_path / "run"
    assert main(["compare", "--table", str(table_path), "--out", str(out), "--cv", "3"]) == 0
    results = pd.read_csv(out / "results.csv")
    assert len(results) == 3
    assert "roc_auc" in capsys.readouterr().out


def _table_csv(tmp_path):
    (tmp_path / "coding.fa").write_bytes(synthetic_fasta(40, 0))
    (tmp_path / "ncrna.fa").write_bytes(synthetic_fasta(40, 1))
    table_path = tmp_path / "table.csv"
    main(["build-table", "--coding_protein", str(tmp_path / "coding.fa"),
          "--ncRNA", str(tmp_path / "ncrna.fa"), "--out", str(table_path)])
    return table_path


def test_tune_then_fit_equals_one_run_and_writes_no_model_before_fitting(tmp_path):
    table = str(_table_csv(tmp_path))
    # class-balance gives SVM a class_weight dict with int keys, which must survive the round trip.
    base = ["compare", "--table", table, "--cv", "3", "--models", "xgboost", "svm", "--class-balance", "auto"]
    assert main([*base, "--out", str(tmp_path / "all")]) == 0
    assert main([*base, "--out", str(tmp_path / "tune"), "--tune-only"]) == 0
    tune_dir = tmp_path / "tune"
    assert (tune_dir / "tuning.csv").is_file() and (tune_dir / "tuning" / "svm.joblib").is_file()
    assert not (tune_dir / "results.csv").exists() and not (tune_dir / "models").exists()

    assert main(["compare", "--from-tuning", str(tune_dir), "--out", str(tmp_path / "fit")]) == 0
    one_go = pd.read_csv(tmp_path / "all" / "results.csv")
    two_stages = pd.read_csv(tmp_path / "fit" / "results.csv")
    pd.testing.assert_frame_equal(one_go, two_stages)
    config = json.loads((tmp_path / "fit" / "run_config.json").read_text())
    assert config["stage"] == "fit" and config["tuned_from"] == str(tune_dir)
    assert (tmp_path / "fit" / "models" / "xgboost_booster.json").is_file()


def test_fit_refuses_a_search_made_on_other_data_or_settings(tmp_path, capsys):
    table_path = _table_csv(tmp_path)
    tune_dir = tmp_path / "tune"
    assert main(["compare", "--table", str(table_path), "--cv", "3", "--models", "xgboost",
                 "--out", str(tune_dir), "--tune-only"]) == 0
    with pytest.raises(SystemExit):
        main(["compare", "--from-tuning", str(tune_dir), "--seed", "7", "--out", str(tmp_path / "x")])
    assert "comes from the search" in capsys.readouterr().err

    table = pd.read_csv(table_path)
    table.iloc[1:].to_csv(table_path, index=False)
    with pytest.raises(ValueError, match="other data or another split"):
        main(["compare", "--from-tuning", str(tune_dir), "--out", str(tmp_path / "y")])

    with pytest.raises(SystemExit):
        main(["compare", "--from-tuning", str(tmp_path / "nothing"), "--out", str(tmp_path / "z")])


def test_winner_ranks_by_train_cv_and_refuses_an_unfinished_run(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    # Test F1 and CV F1 disagree on purpose: the test split must never choose the algorithm.
    pd.DataFrame({"model": ["xgboost", "svm", "random_forest"], "cv_f1": [0.97, 0.99, 0.95],
                  "f1": [0.99, 0.96, 0.95]}).to_csv(run / "results.csv", index=False)
    with pytest.raises(SystemExit) as exc:
        main(["winner", str(run)])
    assert exc.value.code == 1
    assert "did not finish" in capsys.readouterr().err

    (run / "run_config.json").write_text("{}")
    assert main(["winner", str(run)]) == 0
    assert capsys.readouterr().out.strip() == "svm"
    assert main(["winner", str(run), "--metric", "f1"]) == 0
    assert capsys.readouterr().out.strip() == "xgboost"


def _fasta_payload():
    return {"coding_protein": synthetic_fasta(40, 0), "ncRNA": synthetic_fasta(40, 1)}


def test_prepare_table_builds_loads_and_rebuilds_a_stale_cache(tmp_path):
    from app.training.modules.dataset import group_summary, prepare_table

    fasta = _fasta_payload()
    path = tmp_path / "t.csv"
    table, status = prepare_table(fasta_by_class=fasta)
    assert status == "built" and len(table) == 80
    assert group_summary(table)["rows_with_group"] == 80

    _, status = prepare_table(path, fasta)
    assert status == "built" and path.is_file()
    _, status = prepare_table(path, fasta)
    assert status == "loaded"
    _, status = prepare_table(path)  # table only: trusted as is
    assert status == "loaded"

    changed = {**fasta, "ncRNA": synthetic_fasta(40, 1, seed=5)}
    _, status = prepare_table(path, changed)
    assert status == "rebuilt"
    with pytest.raises(ValueError):
        prepare_table()


def test_a_table_cached_under_another_grouping_is_rebuilt(tmp_path):
    """A table whose group column means something else must not be reused: the split assumes
    the current meaning, and the old one put strains of a species on both sides."""
    import json
    from app.training.modules.dataset import prepare_table

    fasta = _fasta_payload()
    path = tmp_path / "t.csv"
    prepare_table(path, fasta)
    meta_path = path.with_name(path.name + ".meta.json")
    meta = json.loads(meta_path.read_text())
    assert meta["grouping"] == "binomial-v1"

    meta.pop("grouping")  # as every table built before the grouping was fixed
    meta_path.write_text(json.dumps(meta))
    _, status = prepare_table(path, fasta)
    assert status == "rebuilt"


def test_cli_compare_builds_table_from_fasta(tmp_path, capsys):
    (tmp_path / "coding.fa").write_bytes(synthetic_fasta(40, 0))
    (tmp_path / "ncrna.fa").write_bytes(synthetic_fasta(40, 1))
    out = tmp_path / "run"
    args = ["compare", "--coding_protein", str(tmp_path / "coding.fa"), "--ncRNA", str(tmp_path / "ncrna.fa"),
            "--table", str(tmp_path / "t.csv"), "--out", str(out), "--cv", "3", "--models", "random_forest"]
    assert main(args) == 0
    assert "table built" in capsys.readouterr().out
    results = pd.read_csv(out / "results.csv")
    assert list(results["model"]) == ["random_forest"]
    assert main(args + ["--no-stratify"]) == 0
    assert "table loaded" in capsys.readouterr().out
    assert json.loads((out / "run_config.json").read_text())["stratify"] is False


def test_cli_requires_table_or_both_fasta(tmp_path):
    with pytest.raises(SystemExit):
        main(["compare", "--out", str(tmp_path)])
    with pytest.raises(SystemExit):
        main(["compare", "--ncRNA", "x.fa", "--out", str(tmp_path)])


def test_stratify_keeps_class_ratio_and_unstratified_split_is_grouped():
    from app.training.modules.dataset import train_test_indices

    y = (np.arange(100) % 10 == 0).astype(int)
    groups = np.array([f"g{i // 5}" for i in range(100)])
    _, test = train_test_indices(y, groups, 0.2, seed=1, stratify=True)
    assert 0.05 <= y[test].mean() <= 0.2
    train, test = train_test_indices(y, groups, 0.2, seed=1, stratify=False)
    assert not set(groups[train]) & set(groups[test])


def test_species_report_and_per_species_outputs(tmp_path):
    from app.training.modules.dataset import fold_class_counts, species_report
    from app.training.modules.evaluation import per_species_metrics

    y = np.array([0, 0, 0, 1, 1, 1, 1, 0])
    groups = np.array(["a", "a", "a", "b", "b", "b", "b", "c"])
    summary, counts = species_report(y, groups, min_n=2)
    assert summary["groups"] == 3 and summary["single_class_groups"] == 3 and summary["eligible_groups"] == 0
    assert summary["largest_group_share"] == pytest.approx(0.5)
    assert fold_class_counts(np.array([0, 1] * 10), None, 5, 0, True)[0]["n_ncRNA"] == 2

    pred = np.array([0, 0, 1, 1, 1, 0, 1, 0])
    table = per_species_metrics(y, pred, groups, min_n=2).set_index("group")
    assert table.loc["b", "recall_ncRNA"] == pytest.approx(0.75) and np.isnan(table.loc["b", "f1"])
    assert table.loc["a", "recall_coding"] == pytest.approx(2 / 3)

    X, y2, g = split_xy(synthetic_table(n_per_class=60))
    result = pipeline.compare_models(X, y2, g, model_names=["random_forest"], cv=3, min_species_n=3,
                                     output_dir=tmp_path)
    assert (tmp_path / "species_counts.csv").is_file()
    assert (tmp_path / "per_species_random_forest.csv").is_file()
    assert "species_summary" in result.config and len(result.config["cv_fold_class_counts"]) == 3


def test_estimate_counts_records_and_extrapolates(tmp_path):
    from app.training.modules.estimate import count_fasta_records, estimate, fit_power_law, measure_fit_times

    path = tmp_path / "x.fa"
    path.write_bytes(synthetic_fasta(7, 0))
    assert count_fasta_records(path) == 7

    a, b = fit_power_law({1000: 1.0, 2000: 4.0, 4000: 16.0})
    assert b == pytest.approx(2.0, abs=0.01) and a * 1000**b == pytest.approx(1.0, rel=0.05)
    assert fit_power_law({1000: 1.0}) is None

    table = synthetic_table(n_per_class=80)
    times = measure_fit_times(table, ["random_forest"], [40, 80, 160], max_fit_s=60)
    result = estimate(times, total_rows=1_000_000, cv=5, n_iter=4, n_jobs=8)
    row = result.iloc[0]
    assert row["model"] == "random_forest" and row["fits"] == 25
    assert row["wall_hours_max"] >= row["wall_hours_min"] > 0


def test_sample_fasta_records_is_streaming_deterministic_and_bounded(tmp_path):
    from app.training.modules.dataset import sample_fasta_records
    from app.utils.fasta_parser import parse_fasta_bytes

    path = tmp_path / "big.fa"
    path.write_bytes(synthetic_fasta(60, 0))
    all_headers = {r.header for r in parse_fasta_bytes(path.read_bytes())}
    a = sample_fasta_records(path, 10, seed=1)
    assert a == sample_fasta_records(path, 10, seed=1)
    assert a != sample_fasta_records(path, 10, seed=2)
    headers = [r.header for r in parse_fasta_bytes(a)]
    assert len(headers) == 10 and len(set(headers)) == 10 and set(headers) <= all_headers
    assert len(parse_fasta_bytes(sample_fasta_records(path, 1000))) == 60


def test_cli_neg_ratio_samples_the_coding_class(tmp_path, capsys):
    (tmp_path / "coding.fa").write_bytes(synthetic_fasta(200, 0))
    (tmp_path / "ncrna.fa").write_bytes(synthetic_fasta(40, 1))
    out = tmp_path / "run"
    assert main(["compare", "--coding_protein", str(tmp_path / "coding.fa"), "--ncRNA", str(tmp_path / "ncrna.fa"),
                 "--table", str(tmp_path / "t.csv"), "--out", str(out), "--cv", "3", "--models", "random_forest",
                 "--neg-ratio", "2"]) == 0
    assert "sampled 80" in capsys.readouterr().out
    assert len(pd.read_csv(tmp_path / "t.csv")) == 120


def _compare_argv(tmp_path, out, *extra):
    return ["compare", "--coding_protein", str(tmp_path / "coding.fa"), "--ncRNA", str(tmp_path / "ncrna.fa"),
            "--table", str(tmp_path / "t.csv"), "--out", str(out), "--cv", "3",
            "--models", "random_forest", "--neg-ratio", "2", *extra]


def test_subsample_is_saved_and_its_provenance_recorded(tmp_path):
    """Without the seed, the source hash and the sample itself, a balanced run cannot be
    traced back to the data it used: that is what has to be declared in a paper."""
    from app.training.modules.dataset import sha256_file
    from app.utils.fasta_parser import parse_fasta_bytes

    (tmp_path / "coding.fa").write_bytes(synthetic_fasta(200, 0))
    (tmp_path / "ncrna.fa").write_bytes(synthetic_fasta(40, 1))
    out, sample = tmp_path / "run", tmp_path / "sample" / "coding_sample.fa"
    assert main(_compare_argv(tmp_path, out, "--save-sample", str(sample), "--sample-seed", "7")) == 0

    assert len(parse_fasta_bytes(sample.read_bytes())) == 80
    sub = json.loads((out / "run_config.json").read_text())["provenance"]["subsample"]
    assert sub["seed"] == 7 and sub["k"] == 80 and sub["neg_ratio"] == 2
    assert sub["source_sha256"] == sha256_file(tmp_path / "coding.fa")
    assert sub["saved_to"] == str(sample.resolve())
    assert "sample_fasta_records" in sub["sampler"]


def test_sample_seed_is_independent_of_the_split_seed(tmp_path):
    (tmp_path / "coding.fa").write_bytes(synthetic_fasta(200, 0))
    (tmp_path / "ncrna.fa").write_bytes(synthetic_fasta(40, 1))
    samples = {}
    for split_seed in ("1", "2"):
        path = tmp_path / f"s{split_seed}.fa"
        assert main(_compare_argv(tmp_path, tmp_path / f"run{split_seed}", "--save-sample", str(path),
                                  "--sample-seed", "7", "--seed", split_seed)) == 0
        samples[split_seed] = path.read_bytes()
        (tmp_path / "t.csv").unlink()
    assert samples["1"] == samples["2"]

    other = tmp_path / "other.fa"
    assert main(_compare_argv(tmp_path, tmp_path / "run3", "--save-sample", str(other), "--sample-seed", "8")) == 0
    assert other.read_bytes() != samples["1"]


def test_provenance_and_parse_stats_survive_a_reused_table(tmp_path):
    """read_csv drops ``attrs``, so a run that reuses its cached table used to report
    neither, losing the record of which data produced it."""
    (tmp_path / "coding.fa").write_bytes(synthetic_fasta(200, 0))
    (tmp_path / "ncrna.fa").write_bytes(synthetic_fasta(40, 1))
    first, second = tmp_path / "run1", tmp_path / "run2"
    assert main(_compare_argv(tmp_path, first, "--sample-seed", "7")) == 0
    assert main(_compare_argv(tmp_path, second, "--sample-seed", "7")) == 0

    for out in (first, second):
        config = json.loads((out / "run_config.json").read_text())
        assert config["provenance"]["subsample"]["seed"] == 7
        assert config["parse_stats"]["ncRNA"]["kept"] == 40


def test_out_of_fold_scores_are_saved_for_every_model(tmp_path):
    """Re-deriving a cutoff otherwise costs a full cross_val_predict, the most expensive
    part of a run after the search."""
    X, y, groups = split_xy(synthetic_table(60))
    out = tmp_path / "run"
    result = pipeline.compare_models(X, y, groups, ["random_forest"], cv=3, output_dir=out)
    saved = np.load(out / "oof" / "random_forest.npz")
    assert saved["scores"].shape == saved["y"].shape
    assert len(saved["y"]) == result.config["n_train"]  # the split is by species, not an exact 20 %


def test_each_model_is_saved_as_soon_as_it_finishes(tmp_path, monkeypatch):
    X, y, g = split_xy(synthetic_table(n_per_class=60))
    calls = {"n": 0}
    real_fit_best = pipeline.fit_best

    def failing_fit_best(spec, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("boom")
        return real_fit_best(spec, *args, **kwargs)

    monkeypatch.setattr(pipeline, "fit_best", failing_fit_best)
    with pytest.raises(RuntimeError, match="boom"):
        pipeline.compare_models(X, y, g, model_names=["xgboost", "random_forest"], cv=3, output_dir=tmp_path)
    assert (tmp_path / "models" / "xgboost.joblib").is_file()
    assert (tmp_path / "models" / "xgboost_booster.pkl").is_file()
    assert list(pd.read_csv(tmp_path / "results.csv")["model"]) == ["xgboost"]


def test_a_saved_model_ships_the_cutoff_it_was_evaluated_at(tmp_path):
    """A run's model must be deployable without anyone copying a threshold by hand."""
    from app.utils.model_loader import load_metadata

    (tmp_path / "coding.fa").write_bytes(synthetic_fasta(40, 0))
    (tmp_path / "ncrna.fa").write_bytes(synthetic_fasta(40, 1))
    out = tmp_path / "run"
    assert main(["compare", "--coding_protein", str(tmp_path / "coding.fa"),
                 "--ncRNA", str(tmp_path / "ncrna.fa"), "--table", str(tmp_path / "t.csv"),
                 "--out", str(out), "--cv", "3", "--models", "xgboost"]) == 0

    reported = pd.read_csv(out / "results.csv").set_index("model").loc["xgboost", "threshold"]
    for name in ("xgboost.joblib", "xgboost_booster.pkl"):
        meta = load_metadata(out / "models" / name)
        assert meta["threshold"] == pytest.approx(reported)
        assert meta["positive_class"] == "ncRNA"


def test_every_entry_point_declares_the_same_seed():
    """A seed spelled once per module drifts, and a drifted one silently redraws the CDS sample.

    The paper names one seed, so every entry point a person can run must resolve to ``DEFAULT_SEED``
    without being told. 42 is excluded on purpose, to keep a published run distinguishable from the
    co-author's original, unseeded draw.
    """
    import importlib
    import inspect

    from app.training import DEFAULT_SEED
    from app.training.modules.dataset import sample_fasta_records, train_test_indices
    from app.training.modules.models import get_model_specs
    from app.training.modules.tuning import tune

    assert DEFAULT_SEED != 42
    for func in (pipeline.compare_models, sample_fasta_records, train_test_indices, get_model_specs, tune):
        assert inspect.signature(func).parameters["seed"].default == DEFAULT_SEED, func.__name__

    for module in ("s00_run_all", "s03_sample_balanced", "s03_1_estimate_runtime", "s04_tune_hyperparameters",
                   "s06_train_full"):
        step = importlib.import_module(f"app.training.{module}")
        # Each step builds its parser inside main(), so --help is how its defaults are exercised;
        # it must at least start and exit cleanly on every platform.
        with pytest.raises(SystemExit) as exit_info:
            step.main(["--help"])
        assert exit_info.value.code == 0, module
        assert "default=DEFAULT_SEED" in inspect.getsource(step), \
            f"{module} spells its own seed instead of taking DEFAULT_SEED"


def test_a_declared_exclusion_keeps_its_assembly_out_and_rebuilds_a_table_without_it(tmp_path):
    """An excluded assembly must not reach the table, and a table cached without that exclusion
    must be rebuilt rather than reused: its rows are exactly the ones this run refuses to train on.

    The label may be written with or without the ``_gca_<accession>`` tail, since a person copies it
    from the paper, where the strain is named but the accession is not.
    """
    from app.training.modules.dataset import prepare_table

    keep = synthetic_fasta(40, 1, seed=3, n_groups=4)
    drop = (b">ENSB:x1|Genus_best7613_gca_000328745.ASM1v1.ncrna.fa\nACGTACGTACGTACGTACGT\n"
            b">ENSB:x2|Genus_best7613_gca_000328745.ASM1v1.ncrna.fa\nTTTACGTACGTACGTACGTA\n")
    fasta = {"coding_protein": synthetic_fasta(40, 0, seed=3, n_groups=4), "ncRNA": keep + drop}
    path = tmp_path / "t.csv"

    full, _ = prepare_table(path, fasta)
    assert "Genus_best7613" in set(full[GROUP_COLUMN])

    exclude = frozenset(["Genus_best7613"])
    trimmed, status = prepare_table(path, fasta, exclude=exclude)
    assert status == "rebuilt", "a table cached without the exclusion must not be reused"
    assert "Genus_best7613" not in set(trimmed[GROUP_COLUMN])
    assert len(trimmed) == len(full) - 2
    assert trimmed.attrs["parse_stats"]["ncRNA"]["skipped_excluded"] == 2

    again, status = prepare_table(path, fasta, exclude=exclude)
    assert status == "loaded", "the same exclusion must reuse the table it built"
    assert len(again) == len(trimmed)


def test_an_exclusion_is_not_announced_unless_it_is_applied(tmp_path):
    """A run given only a cached table cannot honour an exclusion, so it must not claim to.

    Audit r2 V1, closed in round 3 by refusing instead of ignoring. The step scripts always pass both
    FASTA, which does rebuild the table, so this is the path a reader takes when they reproduce from
    the published table CSV instead of the FASTA: there the exclusion silently did not happen while
    the log said it had.
    """
    from app.training.modules.dataset import prepare_table

    fasta = {"coding_protein": synthetic_fasta(40, 0, seed=3, n_groups=4),
             "ncRNA": synthetic_fasta(40, 1, seed=3, n_groups=4)
             + b">ENSB:x1|Genus_best7613_gca_000328745.ASM1v1.ncrna.fa\nACGTACGTACGTACGTACGT\n"}
    path = tmp_path / "t.csv"
    prepare_table(path, fasta)  # cached WITHOUT the exclusion

    with pytest.raises(ValueError, match="Cannot honour the declared exclusions"):
        prepare_table(path, exclude=frozenset({"Genus_best7613"}))

    # The same table with no exclusion to honour still loads, so nothing else is blocked.
    again, status = prepare_table(path)
    assert status == "loaded" and len(again) == 81

    # And the CLI refuses before it announces, since it was the announcement that misled.
    (tmp_path / "ex.txt").write_text("Genus_best7613\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        main(["compare", "--table", str(path), "--exclude-file", str(tmp_path / "ex.txt"),
              "--out", str(tmp_path / "run"), "--models", "xgboost", "--cv", "2", "--n-jobs", "1"])
    assert not (tmp_path / "run").exists(), "it must stop before writing a run"


def test_a_balanced_draw_stays_balanced_when_an_assembly_is_excluded(tmp_path):
    """The point of a 1:1 set: both classes must end with the same count, exclusions included.

    The exclusion used to be applied after the draw, which took its own records out of each class
    independently: the ncRNA lost a fixed 24 and the coding class lost whatever the draw happened to
    pick up, so the "balanced" table came out 30,172 against ~30,167.
    """
    from app.training.modules.dataset import LABEL_COLUMN

    banned = b"".join(
        b">ENSB:bad%d|Genus_best7613_gca_000328745.ASM1v1.%s.fa\nACGTACGTACGTACGTACGT\n" % (i, kind)
        for kind in (b"ncrna", b"cds.all") for i in range(6)
    )
    ncrna = tmp_path / "ncrna.fa"
    coding = tmp_path / "coding.fa"
    ncrna.write_bytes(synthetic_fasta(30, 1, seed=6, n_groups=5) + banned)
    coding.write_bytes(synthetic_fasta(300, 0, seed=7, n_groups=5) + banned)
    exclusions = tmp_path / "ex.txt"
    exclusions.write_text("Genus_best7613\n", encoding="utf-8")

    main(["compare", "--coding_protein", str(coding), "--ncRNA", str(ncrna),
          "--table", str(tmp_path / "t.csv"), "--neg-ratio", "1", "--exclude-file", str(exclusions),
          "--out", str(tmp_path / "run"), "--models", "xgboost", "--cv", "2", "--n-jobs", "1"])

    table = pd.read_csv(tmp_path / "t.csv")
    counts = table[LABEL_COLUMN].value_counts().to_dict()
    assert counts[0] == counts[1] == 30, f"a 1:1 draw came out {counts}"
    assert not table["seq_id"].str.contains("best7613").any()


def test_every_step_says_how_to_launch_it_when_run_as_a_file(tmp_path):
    """Running a step as a file, not with ``-m``, must explain itself instead of raising ImportError.

    A co-author on Windows and a reviewer unzipping the standalone bundle both reach for the file,
    and ``ModuleNotFoundError: No module named 'app'`` names neither the cause nor the cure. The
    guard has to name the step's own module, so a renamed or newly added step cannot print someone
    else's command.

    ``app`` is made unimportable on purpose for the subprocess, which is the situation the guard is
    for. Running the file plainly only reproduces it where the project is not installed: with
    ``pip install -e .`` the package is on the path however the file is launched, so the guard never
    fires and this test used to pass or fail according to the machine it ran on.
    """
    import os
    import subprocess
    import sys
    from pathlib import Path

    blocker = tmp_path / "sitecustomize.py"
    blocker.write_text(
        "import sys\n"
        "class _NoApp:\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'app' or name.startswith('app.'):\n"
        "            raise ModuleNotFoundError(\"No module named 'app'\", name='app')\n"
        "sys.meta_path.insert(0, _NoApp())\n")
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}

    steps = sorted(Path("app/training").glob("s[0-9]*.py")) + [Path("app/training/run.py")]
    assert len(steps) >= 15, "steps not found: run this from backend/"
    for step in steps:
        done = subprocess.run([sys.executable, str(step)], capture_output=True, text=True,
                              timeout=60, env=env)
        assert done.returncode != 0, step.name
        message = done.stdout + done.stderr
        assert "Traceback" not in message, f"{step.name} raised instead of explaining:\n{message}"
        assert f"python -m app.training.{step.stem}" in message, f"{step.name} names another module"


def test_the_bare_chain_command_starts_nothing_without_a_terminal():
    """``s00_run_all`` with no arguments must not occupy the machine for hours on its own.

    The command is short and easy to reach for while exploring, and step 6 writes a new run folder
    and trains on 4.25 M sequences. With no terminal to ask, the only safe answer is to stop and say
    how to launch it unattended.
    """
    from app.training import s00_run_all

    with pytest.raises(SystemExit) as stopped:
        s00_run_all.main([])
    assert "--yes" in str(stopped.value)
    assert s00_run_all.main(["--dry-run"]) == 0


def test_declining_the_confirmation_imports_no_step(monkeypatch):
    """Answering no must return before any step module is even imported."""
    import importlib

    from app.training import s00_run_all

    monkeypatch.setattr(s00_run_all.sys, "stdin",
                        type("Terminal", (), {"isatty": staticmethod(lambda: True)})())
    monkeypatch.setattr(s00_run_all, "confirm", lambda *args, **kwargs: False)
    monkeypatch.setattr(s00_run_all, "unmet_needs", lambda modules, tools: [])  # not what is under test

    def refuse(name, *args, **kwargs):
        raise AssertionError(f"a declined chain imported {name}")

    monkeypatch.setattr(importlib, "import_module", refuse)
    assert s00_run_all.main([]) == 0
