"""Steps 10 and 11: an explanation must describe the model the run chose, on the rows it was
fitted on, and the figures must be drawn from those same rows.

SHAP itself is an optional extra, so these tests cover the part that decides *what* gets explained,
which is where an explanation goes quietly wrong: the wrong model, or rows the model never saw.
The beeswarm and the dependence panels, which SHAP itself draws, are left to the steps' own runs on
real data; the bar figure needs no SHAP and is checked here.
"""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from app.training.modules.dataset import FEATURE_COLUMNS, GROUP_COLUMN, LABEL_COLUMN
from app.training.s10_shap import main, need_interpret_packages, rows_of_the_fit, shap_folder


@pytest.fixture(autouse=True)
def packages_present(monkeypatch):
    """The decisions under test happen before SHAP is touched; the extra need not be installed."""
    monkeypatch.setattr("app.training.s10_shap.need_interpret_packages", lambda: None)


def make_run(tmp_path, rows=40, winner="xgboost", cv_f1=(("xgboost", 0.99), ("svm", 0.80))):
    """A finished run folder, its table, and a correct train_idx digest for that table."""
    rng = np.random.default_rng(0)
    # Dirichlet rows sum to 1, which is what a codon-frequency table must satisfy.
    table = pd.DataFrame(rng.dirichlet(np.ones(len(FEATURE_COLUMNS)), rows), columns=FEATURE_COLUMNS)
    table[LABEL_COLUMN] = ([0, 1] * rows)[:rows]
    table[GROUP_COLUMN] = [f"Genus_sp{i % 10}" for i in range(rows)]
    table_path = tmp_path / "table.csv"
    table.to_csv(table_path, index=False)

    run = tmp_path / "balanced_fit_20260101_0000"
    (run / "models").mkdir(parents=True)
    for name, _ in cv_f1:
        (run / "models" / f"{name}.joblib").write_bytes(b"not a real model")
    pd.DataFrame([{"model": n, "cv_f1": s} for n, s in cv_f1]).to_csv(run / "results.csv", index=False)

    from app.training.modules.dataset import load_table, train_test_indices
    from app.training.modules.pipeline import data_fingerprint
    X, y, groups = load_table(table_path)
    train_idx, _ = train_test_indices(y, groups, test_size=0.2, seed=2027)
    digest = data_fingerprint(X[FEATURE_COLUMNS], y, groups, train_idx)["train_idx_sha256"]

    (run / "run_config.json").write_text(json.dumps({
        "cli_args": {"table": str(table_path), "test_size": 0.2, "seed": 2027},
        "fingerprint": {"train_idx_sha256": digest},
    }), encoding="utf-8")
    return run, table_path, winner


def test_the_rows_explained_are_the_rows_the_run_trained_on(tmp_path):
    run, _, _ = make_run(tmp_path)
    X, where = rows_of_the_fit(run, None, "train")
    assert "train" in where
    assert list(X.columns) == FEATURE_COLUMNS
    whole, _ = rows_of_the_fit(run, None, "all")
    assert 0 < len(X) < len(whole)


def test_a_table_that_no_longer_reproduces_the_split_is_refused(tmp_path):
    """A changed table would explain the model with rows it never saw, so the step must stop."""
    run, table_path, _ = make_run(tmp_path)
    table = pd.read_csv(table_path)
    table.iloc[:-1].to_csv(table_path, index=False)  # one row fewer moves the split

    with pytest.raises(SystemExit) as refused:
        rows_of_the_fit(run, None, "train")
    message = str(refused.value)
    assert "does not reproduce" in message
    recorded = json.loads((run / "run_config.json").read_text())["fingerprint"]["train_idx_sha256"]
    assert recorded in message  # both digests are shown, so the mismatch can be traced


def test_the_model_explained_is_the_winner_by_cv_f1_not_the_first_file(tmp_path):
    """``random_forest.joblib`` sorts before ``xgboost.joblib``; picking by name is the s07 defect."""
    run, _, _ = make_run(tmp_path, cv_f1=(("random_forest", 0.80), ("xgboost", 0.99)))
    with pytest.raises(Exception) as stopped:  # fails later, at loading the placeholder model
        main(["--run", str(run)])
    assert "random_forest" not in str(stopped.value)


def test_a_model_treeexplainer_cannot_explain_is_refused_by_name(tmp_path):
    run, _, _ = make_run(tmp_path, cv_f1=(("svm", 0.99), ("xgboost", 0.80)))
    with pytest.raises(SystemExit) as refused:
        main(["--run", str(run)])
    assert "svm" in str(refused.value)
    assert "TreeExplainer" in str(refused.value)


def test_the_missing_extra_is_reported_with_the_command_that_installs_it(monkeypatch):
    monkeypatch.setattr("app.training.s10_shap.need_interpret_packages",
                        need_interpret_packages)  # undo the fixture for this one
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    with pytest.raises(SystemExit) as refused:
        need_interpret_packages()
    assert 'pip install -e ".[interpret]"' in str(refused.value)
    assert "shap" in str(refused.value)


def test_the_digest_helper_is_the_one_the_run_recorded():
    """Guards the assumption the refusal rests on: the digest is of the train indices alone."""
    from app.training.modules.pipeline import data_fingerprint
    X = pd.DataFrame(np.zeros((4, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    idx = np.array([0, 2], dtype=np.int64)
    expected = hashlib.sha256(idx.tobytes()).hexdigest()
    assert data_fingerprint(X, np.array([0, 1, 0, 1]), None, idx)["train_idx_sha256"] == expected


# --- Step 11: the figures ---------------------------------------------------------------------

matplotlib = pytest.importorskip("matplotlib", reason="figures need the interpret extra")
matplotlib.use("Agg")

from app.training.s11_shap_figures import figure_a, load_shap  # noqa: E402


@pytest.fixture(autouse=True)
def figure_packages_present(monkeypatch):
    """s11 holds its own reference to the check, so patching s10's attribute does not reach it."""
    monkeypatch.setattr("app.training.s11_shap_figures.need_interpret_packages", lambda: None)


def write_shap(run, rows, model="xgboost", columns=None, dtype="U8"):
    """A ``shap/`` folder as step 10 leaves it, for the rows given."""
    columns = FEATURE_COLUMNS if columns is None else columns
    folder = shap_folder(run)
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    np.savez_compressed(folder / "shap_values.npz",
                        values=rng.normal(size=(len(rows), len(columns))),
                        columns=np.asarray(list(columns), dtype=dtype),
                        rows=np.asarray(rows, dtype=np.int64))
    (folder / "shap_config.json").write_text(json.dumps({
        "model": model, "partition": "train",
        "top_features": list(columns[:3]),
        "interaction_partners": {c: columns[0] for c in columns[:3]},
    }), encoding="utf-8")
    return folder


def train_rows(run):
    config = json.loads((run / "run_config.json").read_text())
    X, _ = rows_of_the_fit(run, config["cli_args"]["table"], "train")
    return X.index.to_numpy()


def test_the_rows_drawn_are_the_rows_shap_explained(tmp_path):
    """The values carry their own row labels, so the table is reindexed onto them, not assumed."""
    run, _, _ = make_run(tmp_path)
    shuffled = train_rows(run)[::-1]
    write_shap(run, shuffled)

    values, X, config = load_shap(run)
    assert list(X.index) == list(shuffled)
    assert list(X.columns) == FEATURE_COLUMNS
    assert len(values) == len(shuffled)
    assert config["model"] == "xgboost"


def test_values_and_table_of_different_lengths_are_refused(tmp_path):
    run, table_path, _ = make_run(tmp_path)
    write_shap(run, train_rows(run))
    table = pd.read_csv(table_path)
    table.iloc[:-1].to_csv(table_path, index=False)  # the split moves, so the rows no longer match

    with pytest.raises(SystemExit):
        load_shap(run)


def test_a_run_without_step_10_says_which_step_is_missing(tmp_path):
    run, _, _ = make_run(tmp_path)
    with pytest.raises(SystemExit) as refused:
        load_shap(run)
    assert "step 10" in str(refused.value)


def test_the_stored_values_are_read_without_unpickling(tmp_path):
    """A pickled array in the npz would execute code on load: reading must refuse it instead."""
    run, _, _ = make_run(tmp_path)
    write_shap(run, train_rows(run), dtype=object)
    with pytest.raises(ValueError, match="allow_pickle"):
        load_shap(run)


def test_figure_a_is_sized_for_the_journal_and_carries_its_provenance(tmp_path):
    """A and B are placed side by side, so A's width is its share of the venue's double column."""
    from app.training.modules import paper_style as ps
    from app.training.s11_shap_figures import PAIR_WIDTHS, pair_height

    run, _, _ = make_run(tmp_path)
    source = write_shap(run, train_rows(run)) / "shap_values.npz"
    values, X, _ = load_shap(run)

    out = figure_a(values, X, tmp_path / "figures", [str(source)], max_display=5, venue="elsevier")
    assert out.exists() and out.stat().st_size > 0
    assert out.with_suffix(".png").exists()
    record = json.loads(out.with_suffix(".prov.json").read_text())
    double = ps.width_mm("double", "elsevier")[0]
    assert record["size"]["width_mm"] == pytest.approx(double * PAIR_WIDTHS[0], abs=0.01)
    assert record["size"]["height_mm"] == pytest.approx(pair_height(5), abs=0.01)
    assert sum(PAIR_WIDTHS) < 1  # the pair fits the column unscaled, with a gutter between them
    assert record["inputs"][0]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()


def test_every_offered_palette_resolves_to_a_colormap():
    """`--palette` and the menu both list these names; a name with no map would fail mid-draw."""
    from app.training.s11_shap_figures import DEFAULT_PALETTE, PALETTES, colormap
    assert DEFAULT_PALETTE in PALETTES
    for name in PALETTES:
        assert colormap(name)(0.0) != colormap(name)(1.0)  # the scale actually goes somewhere


def test_the_combined_figure_holds_the_three_panels_and_letters_them(tmp_path, monkeypatch):
    """B and C are SHAP's own plots, so they are stubbed: what is under test is the layout."""
    from app.training.modules import paper_style as ps
    from app.training import s11_shap_figures as s11

    run, _, _ = make_run(tmp_path)
    source = write_shap(run, train_rows(run)) / "shap_values.npz"
    values, X, config = load_shap(run)
    monkeypatch.setattr(s11, "draw_b", lambda ax, *a, **k: None)
    monkeypatch.setattr(s11, "draw_c", lambda axes, *a, **k: list(config["top_features"]))

    out = s11.figure_abc(values, X, tmp_path / "figures", [str(source)], config,
                         max_display=5, venue="elsevier", palette="viridis")
    figure = matplotlib.pyplot.gcf()
    assert len(figure.axes) == 2 + len(config["top_features"])
    assert [ax.get_title(loc="left") for ax in figure.axes[:3]] == ["(A)", "(B)", "(C)"]
    record = json.loads(out.with_suffix(".prov.json").read_text())
    assert record["size"]["width_mm"] == pytest.approx(ps.width_mm("double", "elsevier")[0])
    assert record["size"]["height_mm"] == pytest.approx(s11.pair_height(5) + 70.0)


def test_the_table_of_figure_a_ranks_every_feature_with_its_interval(tmp_path):
    """The figure shows twenty; the text may quote any of the sixty-four, so the CSV holds all."""
    import pandas as pd
    from app.training.s11_shap_figures import table_a

    run, _, _ = make_run(tmp_path)
    write_shap(run, train_rows(run))
    values, X, _ = load_shap(run)

    table = pd.read_csv(table_a(values, X, tmp_path / "figures"))
    assert len(table) == len(FEATURE_COLUMNS)
    assert list(table["rank"]) == sorted(table["rank"])
    assert table["mean_abs_shap"].is_monotonic_decreasing
    assert (table["ci95_low"] <= table["mean_abs_shap"]).all()
    assert (table["mean_abs_shap"] <= table["ci95_high"]).all()
    assert (table["n_sequences"] == len(values)).all()


def test_the_table_of_figure_c_carries_the_partner_of_each_panel(tmp_path):
    """One row per sequence and panel: a column per panel could not name the partner."""
    import pandas as pd
    from app.training.s11_shap_figures import table_c

    run, _, _ = make_run(tmp_path)
    write_shap(run, train_rows(run))
    values, X, config = load_shap(run)

    table = pd.read_csv(table_c(values, X, tmp_path / "figures", config))
    panels = config["top_features"]
    assert len(table) == len(values) * len(panels)
    assert set(table["panel"]) == set(panels)
    for panel in panels:
        rows = table[table["panel"] == panel]
        assert set(rows["partner"]) == {config["interaction_partners"][panel]}
        assert rows["frequency"].to_numpy() == pytest.approx(X[panel].to_numpy())


def test_each_run_and_each_venue_gets_its_own_folder():
    """Two runs drawn into one folder would overwrite each other without a word of warning."""
    from pathlib import Path

    from app.training.s11_shap_figures import output_folder

    base = Path("app/training/figures")
    paper = output_folder(base, "balanced_fit_20261222_1843", "default")
    other = output_folder(base, "full_20261222_1850", "default")
    document = output_folder(base, "balanced_fit_20261222_1843", "gdocs")
    assert paper == base / "balanced_fit_20261222_1843"
    assert paper != other
    assert document == paper / "gdocs"  # beside the paper's set, never on top of it


def test_the_interaction_partner_is_the_majority_of_seeded_draws(monkeypatch):
    """shap draws 10,000 rows with no seed of its own, so a single call is not an answer."""
    import sys

    from app.training.s10_shap import interaction_partners

    calls = []
    # Four draws out of five say GAA; the first one, taken alone, would have said AGG.
    answers = iter([1, 0, 0, 0, 0])

    class FakeShap:
        @staticmethod
        def approximate_interactions(feature, values, X):
            calls.append(feature)
            return [next(answers)]

    monkeypatch.setitem(sys.modules, "shap", FakeShap)
    X = pd.DataFrame(np.zeros((3, 2)), columns=["GAA", "AGG"])
    chosen, votes = interaction_partners(np.zeros((3, 2)), X, ["TAA"], seed=2027, repeats=5)

    assert chosen["TAA"] == "GAA"  # the majority, never the first draw
    assert votes["TAA"] == {"GAA": 4, "AGG": 1}
    assert len(calls) == 5


def test_the_shap_output_sits_beside_the_runs_and_is_never_taken_for_one(tmp_path):
    """runs/shap/<run>/ gathers every explanation, and must not itself look like a run."""
    run, _, _ = make_run(tmp_path)
    folder = write_shap(run, train_rows(run))
    assert folder == run.parent / "shap" / run.name
    assert not (folder / "run_config.json").exists()  # finished_runs() would otherwise return it
    assert load_shap(run)[2]["model"] == "xgboost"  # and step 11 finds it there
