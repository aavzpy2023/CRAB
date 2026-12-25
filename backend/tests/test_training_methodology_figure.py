"""Step 22: the methodology figure reads its settings from the launch, and the two phases must agree.

The figure's claim is that the comparison and the deployed model were obtained by one protocol, so a
launch whose phases disagree about the seed, the folds or the split is refused instead of drawn.
"""
import json

import pandas as pd
import pytest

from app.training.s22_methodology_figure import (OVERVIEW, STAGES, draw_overview, load_protocol,
                                                  main, number)

SETTINGS = {"seed": 2027, "cv": 5, "test_size": 0.2, "scoring": "f1", "stratify": True,
            "grouped_split": True, "pos_weight": 140.8615}


def phase(launch, name, models, cutoffs, n_train, n_test, coding, ncrna, **extra):
    folder = launch / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "run_config.json").write_text(json.dumps({
        **SETTINGS, **extra, "n_train": n_train, "n_test": n_test,
        "train_class_counts": {"0": coding[0], "1": ncrna[0]},
        "test_class_counts": {"0": coding[1], "1": ncrna[1]}}))
    pd.DataFrame({"model": models, "cv_f1": [0.9 + i / 100 for i in range(len(models))],
                  "threshold": cutoffs}).to_csv(folder / "results.csv", index=False)
    pd.DataFrame({"group": ["Escherichia_coli", "Bacillus_subtilis"],
                  "n_coding": [2, 3], "n_ncRNA": [1, 1]}).to_csv(folder / "species_counts.csv", index=False)
    return folder


@pytest.fixture
def launch(tmp_path):
    """One launch: the comparison names xgboost (highest cv_f1), phase 2 trains it alone."""
    phase(tmp_path, "balanced_fit", ["svm", "xgboost"], [-0.03, 0.57], 8, 2, (4, 1), (4, 1))
    phase(tmp_path, "full", ["xgboost"], [0.488867], 80, 20, (79, 20), (1, 0))
    return tmp_path


def test_this_module_owns_the_numbering_the_workflow_figure_cites():
    """Step 17 reads these numbers instead of printing its own; see its test for what it draws."""
    assert [number(stage) for stage in STAGES] == list(range(1, len(STAGES) + 1))
    assert (number("selection"), number("final")) == (4, 5)


def test_every_setting_comes_from_the_launch(launch):
    protocol = load_protocol(launch)
    assert (protocol.balanced, protocol.complete) == (10, 100)
    assert protocol.ratio == pytest.approx(99 / 1)
    assert (protocol.species, protocol.features, protocol.folds, protocol.seed) == (2, 64, 5, 2027)
    assert protocol.winner == "XGBoost"
    assert protocol.cv_f1 == {"SVM": 0.9, "XGBoost": 0.91}
    assert protocol.cutoff == pytest.approx(0.488867)


@pytest.mark.parametrize("setting, value", [("seed", 7), ("cv", 10), ("test_size", 0.3)])
def test_two_phases_that_followed_different_protocols_are_refused(launch, setting, value):
    config = json.loads((launch / "full" / "run_config.json").read_text())
    (launch / "full" / "run_config.json").write_text(json.dumps({**config, setting: value}))
    with pytest.raises(SystemExit, match=f"phase 1 used {setting}"):
        load_protocol(launch)


def test_a_phase_2_that_trained_another_model_is_refused(launch):
    """Drawing 'XGBoost refitted on everything' when the SVM was refitted would invent a selection."""
    results = pd.read_csv(launch / "full" / "results.csv").assign(model="svm")
    results.to_csv(launch / "full" / "results.csv", index=False)
    with pytest.raises(SystemExit, match="names xgboost the winner but phase 2 trained"):
        load_protocol(launch)


def test_the_figure_and_its_record_are_written_in_the_run(launch):
    assert main(["--run", str(launch)]) == 0
    folder = launch / "full" / "s22_methodology_figure"
    assert {path.name for path in folder.iterdir()} == {
        "fig_methodology.pdf", "fig_methodology.png", "fig_methodology.prov.json",
        "fig_methodology_overview.pdf", "fig_methodology_overview.png",
        "fig_methodology_overview.prov.json"}
    record = json.loads((folder / "fig_methodology.prov.json").read_text())
    assert len(record["inputs"]) == 5


def test_the_overview_carries_no_number_and_no_section_name(launch):
    """The figure the paper carries: what is done, in order. The user, 2026-12-25 — the manuscript's
    sections are still being renamed and renumbered, and the figure has to survive that."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    draw_overview(ax, load_protocol(launch), 180.0, 46.0)
    drawn = [text.get_text() for text in ax.texts if text.get_text()]  # the arrows carry no label
    plt.close(fig)
    models = " · ".join(load_protocol(launch).cv_f1)  # the algorithms compared, read from the run
    assert [text for text in drawn if text != models] == list(OVERVIEW)
    assert models in drawn
    assert not [text for text in drawn if any(char.isdigit() for char in text)]
