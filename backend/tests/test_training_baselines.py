"""Step 26 — the one-line rule baselines the model has to be read against.

The rules are trivial to state and easy to get subtly wrong, and a wrong rule would understate or
overstate what CRAB adds. These tests pin the two definitions everything rests on — "internal"
excludes the terminal stop, and the length cut is fitted on one set and applied to the others — and
the reporting rule that keeps the table honest: an F1 at 1:1 may not be set beside an F1 at 1:141.
"""
import numpy as np
import pandas as pd
import pytest

from app.training.s26_baselines import (SETS, best_length_cut, measure_rule, properties, rules_of,
                                        structure, structure_table)


# --- The rule definitions ----------------------------------------------------------------------

def test_a_terminal_stop_does_not_make_a_coding_record_non_coding():
    """Every annotated CDS ends in a stop. Counting it would call all of them non-coding, and the
    rule would stop being the rule the manuscript reports."""
    length, frame_broken, internal_stop = structure("ATG" + "GCA" * 10 + "TAA")
    assert (length, frame_broken, internal_stop) == (36, False, False)


@pytest.mark.parametrize("sequence, internal", [
    ("ATGTAAGCATAA", True),     # a stop in the middle, and one at the end
    ("ATGGCAGCATAA", False),    # only the terminal stop
    ("ATGTGAGCA", True),
    ("ATGGCA", False),
    ("TAA", False),             # a single codon is the last codon; nothing is internal
    ("", False),
])
def test_what_counts_as_an_internal_in_frame_stop(sequence, internal):
    assert structure(sequence)[2] is internal


@pytest.mark.parametrize("sequence, broken", [("ATGGCA", False), ("ATGGC", True), ("ATGG", True)])
def test_a_length_that_is_not_a_multiple_of_three_is_what_frame_broken_means(sequence, broken):
    assert structure(sequence)[1] is broken


def test_stops_are_read_in_frame_zero_and_not_anywhere_in_the_sequence():
    """``GCTAAC`` holds TAA at offset 2. Out of frame it is not a stop, and a rule that found it
    there would be a different rule — one that no annotation property supports."""
    assert structure("GCTAACGCTAAC")[2] is False


def test_rna_is_folded_to_dna_before_the_codons_are_read():
    """The ncRNA collections carry U; a rule blind to that would score them as stop-free."""
    assert structure("AUGUAAGCAUAA")[2] is True


# --- The length cut, which is the only fitted thing here ----------------------------------------

def test_the_length_cut_is_fitted_where_it_is_told_and_separates_what_it_was_fitted_on():
    short, long_ = [120] * 50, [900] * 50
    length = np.array(short + long_)
    y = np.array([1] * 50 + [0] * 50)

    cut = best_length_cut(length, y)

    assert 120 <= cut < 900
    assert ((length <= cut).astype(int) == y).all()


def test_the_length_rule_carries_the_cut_in_its_own_name():
    """The cut is a number the reader must see, because the row is only meaningful with it."""
    table = structure_table(["ATG" + "GCA" * 10])
    names = list(rules_of(table, 297.0))
    assert any("297" in name for name in names), names
    assert any("fitted on the balanced" in name for name in names), names


# --- What the table reports ---------------------------------------------------------------------

def coding_like(n, codons=20):
    """In frame, no internal stop, ends in one: an annotated CDS."""
    return ["ATG" + "GCA" * codons + "TAA"] * n


def ncrna_like(n):
    """An internal stop and a length that is not a multiple of three: a typical ncRNA record."""
    return ["GGCTAAGCCTGAAC"] * n


def test_the_rules_recover_the_annotation_artefact_they_are_built_on():
    sequences = coding_like(40) + ncrna_like(40)
    y = np.array([0] * 40 + [1] * 40)
    table = structure_table(sequences)

    measured = properties(table, y)

    assert measured["coding_internal_stop_pct"] == 0.0
    assert measured["coding_frame_broken_pct"] == 0.0
    assert measured["ncrna_internal_stop_pct"] == 100.0


def test_every_row_carries_the_prevalence_it_was_read_at():
    """Without it a reader sets an F1 from the 1:1 set beside one from the 1:141 set, which is the
    single most likely way for this table to be misread."""
    y = np.array([0] * 90 + [1] * 10)
    pred = np.array([0] * 90 + [1] * 10)

    summary, _ = measure_rule("r", "external", y, pred, None)

    assert summary["ncrna_rate_pct"] == pytest.approx(10.0)
    assert summary["n"] == 100
    assert summary["set"] == "external"


def test_a_set_with_species_reports_the_per_species_mean_the_manuscript_quotes():
    """Section 3.5 quotes a mean over species, not a pooled figure, so the comparable number has to
    be in the table."""
    y = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    pred = np.array([0, 0, 1, 1, 0, 1, 1, 1])
    species = np.array(["A"] * 4 + ["B"] * 4)

    summary, per_species = measure_rule("r", "external", y, pred, species)

    assert summary["species_measured"] == 2
    assert [row["species"] for row in per_species] == ["A", "B"]
    assert summary["f1_mean_species"] == pytest.approx(
        np.mean([row["f1"] for row in per_species]))
    assert summary["f1_mean_species"] != summary["f1_pooled"]


def test_a_species_with_one_class_only_is_left_out_of_the_mean():
    y = np.array([0, 0, 1, 1, 1, 1])
    pred = np.array([0, 0, 1, 1, 1, 1])
    species = np.array(["Both"] * 4 + ["Only ncRNA"] * 2)

    summary, per_species = measure_rule("r", "external", y, pred, species)

    assert summary["species_measured"] == 1
    assert per_species[0]["species"] == "Both"


def test_the_sets_the_step_knows_are_the_three_the_manuscript_reports():
    assert SETS == ("balanced", "external", "human")
