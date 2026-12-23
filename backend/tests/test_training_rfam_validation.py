"""Step 14: sensitivity on the Rfam set, and the three groupings the section quotes.

The set is ncRNA only, so sensitivity is the one quantity it supports and the table must not grow a
column that needs a negative class. The rest of what is tested here is what makes the number
quotable: the cutoff is the model's own and is never re-estimated, a sequence whose category is not
on record stops the step, the two FASTA really are the same set before and after the exclusion, and
whatever the shared filter drops leaves the denominator rather than disappearing from it.
"""
import numpy as np
import pandas as pd
import pytest

from app.training.s14_validate_rfam import annotate, read_fasta, sensitivity_rows

NCRNA = "GGCATCATCATCATC" * 4


def test_sensitivity_is_counted_per_category_and_per_family_group():
    frame = pd.DataFrame({
        "ncrna_score": [0.9, 0.9, 0.1, 0.9, 0.2],
        "rna_class": ["sRNA", "sRNA", "sRNA", "CRISPR", "CRISPR"],
        "rfam_acc": ["RF1", "RF1", "RF2", "RF3", "RF3"],
        "family_in_training": [True, True, False, True, True],
    }, index=[f"id{i}" for i in range(5)])

    rows = {(r["grouping"], r["group"]): r for r in sensitivity_rows(frame, 0.5, "benchmark")}

    assert rows[("all", "all")]["n"] == 5
    assert rows[("all", "all")]["predicted_ncRNA"] == 3
    assert rows[("all", "all")]["sensitivity"] == 0.6
    assert rows[("rna_class", "sRNA")]["sensitivity"] == round(2 / 3, 6)
    assert rows[("rna_class", "CRISPR")]["sensitivity"] == 0.5
    assert rows[("family_in_training", "detected_in_training")]["n"] == 4
    assert rows[("family_in_training", "not_detected_in_training")]["n"] == 1
    for row in rows.values():
        assert row["predicted_ncRNA"] + row["predicted_coding"] == row["n"]
        assert row["sequence_set"] == "benchmark"


def test_the_table_reports_sensitivity_and_nothing_that_needs_a_negative_class():
    frame = pd.DataFrame({"ncrna_score": [0.9], "rna_class": ["sRNA"], "rfam_acc": ["RF1"],
                          "family_in_training": [True]}, index=["id0"])
    columns = set(sensitivity_rows(frame, 0.5, "benchmark")[0])
    assert columns == {"sequence_set", "grouping", "group", "n", "predicted_ncRNA",
                       "predicted_coding", "sensitivity"}
    assert not columns & {"precision", "specificity", "f1", "mcc", "auc"}


def test_an_empty_group_reports_no_sensitivity_instead_of_zero():
    """A category the clustering emptied must not look like a category CRAB failed on."""
    frame = pd.DataFrame({"ncrna_score": [0.9], "rna_class": ["sRNA"], "rfam_acc": ["RF1"],
                          "family_in_training": [True]}, index=["id0"])
    rows = sensitivity_rows(frame[frame["rna_class"] == "CRISPR"], 0.5, "benchmark")
    assert rows[0]["n"] == 0 and rows[0]["sensitivity"] is None


def test_a_sequence_whose_category_is_not_on_record_stops_the_step():
    table = pd.DataFrame({"esl_id": ["AC1.1/1-10"], "rfam_acc": ["RF1"], "RNA_class": ["sRNA"]})
    scores = pd.Series([0.9, 0.8], index=["AC1.1/1-10", "AC2.1/1-10"])
    with pytest.raises(SystemExit, match="no row in the region table"):
        annotate(scores, table, {"RF1"})


def test_the_family_flag_comes_from_the_list_infernal_produced():
    table = pd.DataFrame({"esl_id": ["A", "B"], "rfam_acc": ["RF1", "RF2"],
                          "RNA_class": ["sRNA", "sRNA"]})
    frame = annotate(pd.Series([0.9, 0.9], index=["A", "B"]), table, {"RF1"})
    assert frame.loc["A", "family_in_training"] and not frame.loc["B", "family_in_training"]


def test_the_filter_tally_says_what_left_the_denominator(tmp_path):
    """Rfam sequences carry IUPAC codes; the step must report the drop, not absorb it."""
    fasta = tmp_path / "set.fa"
    fasta.write_text(f">AC1.1/1-60 description here\n{NCRNA}\n"
                     f">AC2.1/1-60 description here\n{'ACGTWKRY' * 8}\n"
                     f">AC3.1/1-60 description here\n{NCRNA[:30]}\n{NCRNA[30:]}\n")
    sequences, stats = read_fasta(fasta)

    assert set(sequences) == {"AC1.1/1-60", "AC3.1/1-60"}
    assert stats["kept"] == 2 and stats["skipped_invalid"] == 1
    # The third record is wrapped over two lines, as the Rfam FASTA are, and must arrive whole.
    assert sequences["AC3.1/1-60"] == NCRNA


def test_the_identifier_is_cut_at_the_first_space_as_every_tool_cuts_it(tmp_path):
    fasta = tmp_path / "set.fa"
    fasta.write_text(f">AC1.1/1-60 Escherichia coli strain K-12, complete genome\n{NCRNA}\n")
    sequences, _ = read_fasta(fasta)
    assert list(sequences) == ["AC1.1/1-60"]


def test_scores_above_the_cutoff_are_the_ncrna_calls_and_the_cutoff_is_not_half():
    """0.5 is never the threshold here: it is the model's own, and the counts must follow it."""
    frame = pd.DataFrame({"ncrna_score": [0.45, 0.49, 0.51],
                          "rna_class": ["sRNA"] * 3, "rfam_acc": ["RF1"] * 3,
                          "family_in_training": [True] * 3}, index=list("abc"))
    at_deployed = sensitivity_rows(frame, 0.488867, "benchmark")[0]
    at_half = sensitivity_rows(frame, 0.5, "benchmark")[0]
    assert at_deployed["predicted_ncRNA"] == 2
    assert at_half["predicted_ncRNA"] == 1
    assert not np.isclose(at_deployed["sensitivity"], at_half["sensitivity"])
