"""Step 20: the numbers the text quotes about seen and unseen species come from this table."""
import pandas as pd
import pytest

from app.training.s20_seen_unseen_figure import (
    archaeon_key, below_whisker, load_scores, main, summarise,
)

SEEN = {"Bacillus_cereus": 0.98, "Vibrio_cholerae": 0.96, "Yersinia_pestis": 0.97}
UNSEEN = {"Nitrosopumilus_maritimus": 1.0, "Synechocystis_sp": 0.95, "Aquifex_aeolicus": 0.94,
          "Coxiella_burnetii": 0.93, "Rhodopirellula_baltica": 0.27}


@pytest.fixture
def run(tmp_path):
    table = pd.DataFrame([{"species": name, "f1": f1, "seen_in_training": group is SEEN}
                          for group in (UNSEEN, SEEN) for name, f1 in group.items()])
    (tmp_path / "s07_validate_external").mkdir()
    table.to_csv(tmp_path / "s07_validate_external" / "external_validation.csv", index=False)
    return tmp_path


def scores(run):
    return run / "s07_validate_external" / "external_validation.csv"


def test_the_archaeon_key_is_drawn_outside_the_axes():
    """Round-1 comment m15: inside the axes the lone marker reads as another species."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (top, bottom) = plt.subplots(nrows=2, layout="constrained")
    bottom.scatter([0], [0], marker="D", label="Archaeon")
    try:
        assert archaeon_key(fig, (top, bottom)) is True
        assert len(fig.legends) == 1
        assert fig.legends[0].get_texts()[0].get_text() == "Archaeon"
        assert top.get_legend() is None and bottom.get_legend() is None
    finally:
        plt.close(fig)


def test_no_archaeon_no_key():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(layout="constrained")
    ax.scatter([0], [0])
    try:
        assert archaeon_key(fig, (ax,)) is False
        assert not fig.legends
    finally:
        plt.close(fig)


def test_each_group_keeps_its_own_species_and_u(run):
    summary = summarise(load_scores(scores(run))).set_index("group")
    assert summary["species"].to_dict() == {"seen": 3, "unseen": 5}
    assert summary["archaea"].to_dict() == {"seen": 0, "unseen": 1}
    assert summary["f1_median"].to_dict() == pytest.approx({"seen": 0.97, "unseen": 0.94})
    # Counted by hand: each seen species beats every unseen one but the archaeon.
    assert summary["mann_whitney_u"].to_dict() == {"seen": 12, "unseen": 3}
    assert summary["p_two_sided"].nunique() == 1


def test_only_the_species_under_the_whisker_are_named(run):
    table = load_scores(scores(run))
    assert list(below_whisker(table[~table["seen_in_training"]])["species"]) == ["Rhodopirellula_baltica"]
    assert below_whisker(table[table["seen_in_training"]]).empty


@pytest.mark.parametrize("value, reason", [(None, "rerun step 7"), (False, "only one of the two groups")])
def test_a_table_without_the_two_groups_is_refused(run, value, reason):
    pd.read_csv(scores(run)).assign(seen_in_training=value).to_csv(scores(run), index=False)
    with pytest.raises(SystemExit, match=reason):
        load_scores(scores(run))


def test_the_figure_its_record_and_its_numbers_are_written_in_the_run(run):
    assert main(["--run", str(run)]) == 0
    assert {path.name for path in (run / "s20_seen_unseen_figure").iterdir()} == {
        "fig_seen_unseen_f1.pdf", "fig_seen_unseen_f1.png", "fig_seen_unseen_f1.prov.json",
        "seen_unseen_f1.csv"}


def test_the_same_table_redraws_the_same_bytes(run):
    """Audit r3 R3: the creation timestamp was the only thing that differed between two draws."""
    first = run / "a"
    second = run / "b"
    for out in (first, second):
        assert main(["--run", str(run), "--out", str(out)]) == 0
    for name in ("fig_seen_unseen_f1.pdf", "fig_seen_unseen_f1.png", "seen_unseen_f1.csv"):
        assert (first / name).read_bytes() == (second / name).read_bytes(), name


def test_the_record_identifies_the_code_that_drew_the_figure(run):
    """Audit r3 R3: a figure is drawn before its script is committed, so a bare HEAD names the
    commit before it. The script's own digest is what pins the code.

    The script has to be this step's own file. Digesting ``sys.argv[0]`` passed this test while
    recording the test runner here and ``s00_run_all`` in a chained run: the digest was of the
    entry point, so it pinned nothing about the code that drew the figure.
    """
    import hashlib
    import json
    from pathlib import Path

    from app.training import s20_seen_unseen_figure

    assert main(["--run", str(run)]) == 0
    record = json.loads((run / "s20_seen_unseen_figure" / "fig_seen_unseen_f1.prov.json").read_text())
    script = Path(record["script"])
    assert script.is_file()
    assert script == Path(s20_seen_unseen_figure.__file__).resolve()
    assert record["script_sha256"] == hashlib.sha256(script.read_bytes()).hexdigest()
    if record["git_commit"]:
        assert record["git_commit"].endswith("-dirty") or len(record["git_commit"]) == 40
