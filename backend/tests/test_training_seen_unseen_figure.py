"""Step 20: the numbers the text quotes about seen and unseen species come from this table."""
import pandas as pd
import pytest

from app.training.s20_seen_unseen_figure import below_whisker, load_scores, main, summarise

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
