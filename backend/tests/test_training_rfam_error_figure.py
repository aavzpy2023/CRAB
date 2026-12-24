"""Step 21: a bar is a share of its own class, never a count, and both sequence sets are kept."""
import pandas as pd
import pytest

from app.training.s21_rfam_error_figure import load_errors, main

ROWS = [("benchmark", "all", "all", 1100, 0.9),
        ("benchmark", "rna_class", "CRISPR", 100, 0.98),
        ("benchmark", "rna_class", "Antisense", 1000, 0.8),
        ("without_training_similarity", "rna_class", "CRISPR", 90, 0.99),
        ("without_training_similarity", "rna_class", "Antisense", 900, 0.7)]


@pytest.fixture
def run(tmp_path):
    table = pd.DataFrame(ROWS, columns=["sequence_set", "grouping", "group", "n", "sensitivity"])
    (tmp_path / "s14_validate_rfam").mkdir()
    table.to_csv(tmp_path / "s14_validate_rfam" / "rfam_validation.csv", index=False)
    return tmp_path


def scores(run):
    return run / "s14_validate_rfam" / "rfam_validation.csv"


def test_the_smallest_class_can_be_the_worst(run):
    """Antisense is 1 % of this set and holds most of the errors; by rate it is still the worst."""
    table = load_errors(scores(run)).set_index("rna_class")
    assert list(table.index) == ["CRISPR", "Antisense"]  # drawn worst last
    assert table["error_rate"].to_dict() == pytest.approx({"CRISPR": 0.02, "Antisense": 0.2})
    assert table["n"].to_dict() == {"CRISPR": 100, "Antisense": 1000}
    assert table["error_rate_without_similarity"].to_dict() == pytest.approx({"CRISPR": 0.01,
                                                                              "Antisense": 0.3})
    assert table["n_without_similarity"].to_dict() == {"CRISPR": 90, "Antisense": 900}


@pytest.mark.parametrize("keep, reason", [("all", "no rna_class rows"),
                                          ("benchmark", "without_training_similarity")])
def test_a_table_that_lost_a_part_of_step_14_is_refused(run, keep, reason):
    table = pd.read_csv(scores(run))
    kept = table[table["grouping"] == "all"] if keep == "all" else table[table["sequence_set"] == keep]
    kept.to_csv(scores(run), index=False)
    with pytest.raises(SystemExit, match=reason):
        load_errors(scores(run))


def test_the_figure_its_record_and_its_numbers_are_written_in_the_run(run):
    assert main(["--run", str(run)]) == 0
    assert {path.name for path in (run / "s21_rfam_error_figure").iterdir()} == {
        "fig_rfam_error_rate.pdf", "fig_rfam_error_rate.png", "fig_rfam_error_rate.prov.json",
        "rfam_error_rate.csv"}
