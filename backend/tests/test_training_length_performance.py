"""Step 30 — performance by sequence length, the reading the sORF motivation asks for.

The risk here is arithmetic that looks right: a bin whose metrics are computed over the wrong rows,
or a length attributed to the wrong probability. These tests pin the binning, the per-bin metrics
and, above all, the check that refuses a rebuilt length table that is not the trained one's order.
"""
import csv
import gzip

import numpy as np
import pytest

from app.training.s30_length_performance import (BOUNDS, bin_label, bin_rows, check_against_table,
                                                 distribution)


def write_cache(path, rows):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["label", "group", "length"])
        writer.writerows(rows)
    return path


# --- The bins ------------------------------------------------------------------------------------

def test_the_boundaries_are_inclusive_and_leave_no_gap():
    """300 belongs to the bin the referee asks about, not to the one above it."""
    assert bin_label(1) == "1-100"
    assert bin_label(100) == "1-100"
    assert bin_label(101) == "101-200"
    assert bin_label(300) == "201-300"
    assert bin_label(301) == "301-500"
    assert bin_label(BOUNDS[-1]) == "501-1000"
    assert bin_label(BOUNDS[-1] + 1) == ">1000"


def test_every_sequence_falls_in_exactly_one_bin():
    y = np.array([1, 0] * 6)
    lengths = np.array([1, 100, 101, 200, 201, 300, 301, 500, 501, 1000, 1001, 50_000])
    rows = bin_rows(y, np.zeros(12, dtype=int), np.zeros(12), lengths)

    assert sum(row["n"] for row in rows) == 12
    assert [row["n"] for row in rows] == [2, 2, 2, 2, 2, 2]


# --- The metrics inside a bin ---------------------------------------------------------------------

def test_a_bin_reports_what_the_model_did_to_that_bin_alone():
    """Four short sequences the model gets wrong and four long ones it gets right must not average
    into one number: that averaging is what the step exists to undo."""
    y = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    pred = np.array([0, 0, 1, 1, 1, 1, 0, 0])  # wrong on the short ones, right on the long ones
    lengths = np.array([50, 60, 70, 80, 2000, 2100, 2200, 2300])

    rows = {row["bin_nt"]: row for row in bin_rows(y, pred, np.zeros(8), lengths)}

    assert rows["1-100"]["recall_ncRNA"] == 0.0
    assert rows["1-100"]["fpr_coding"] == 1.0
    assert rows["1-100"]["f1"] == 0.0
    assert rows[">1000"]["recall_ncRNA"] == 1.0
    assert rows[">1000"]["fpr_coding"] == 0.0
    assert rows[">1000"]["f1"] == pytest.approx(1.0)


def test_the_class_mix_of_each_bin_travels_with_its_metrics():
    """An F1 of 0.5 in a bin that holds two ncRNA means something else than in one that holds two
    thousand, so the counts are part of the row."""
    y = np.array([1, 0, 0, 0])
    lengths = np.array([50, 50, 50, 50])

    row = bin_rows(y, np.array([1, 0, 0, 0]), np.zeros(4), lengths)[0]

    assert (row["n"], row["n_ncRNA"], row["n_coding"]) == (4, 1, 3)
    assert row["ncRNA_share"] == pytest.approx(0.25)


def test_average_precision_is_left_empty_where_a_bin_has_only_one_class():
    """Not zero: a bin with no ncRNA has no precision-recall curve, and a zero there would read as
    a failure of the model."""
    y = np.array([0, 0, 0, 0])
    rows = bin_rows(y, np.zeros(4, dtype=int), np.array([0.1, 0.2, 0.3, 0.4]), np.array([50] * 4))

    assert np.isnan(rows[0]["average_precision"])
    assert np.isnan(rows[0]["recall_ncRNA"])


def test_average_precision_does_not_depend_on_the_cutoff():
    """The point of reporting it beside F1: it reads the ordering, so a bin where the ordering holds
    and the cutoff is wrong can be told from one where the model is lost."""
    y = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.2, 0.1])  # perfectly ordered, but every call is "coding"
    row = bin_rows(y, np.zeros(4, dtype=int), scores, np.array([50] * 4))[0]

    assert row["f1"] == 0.0
    assert row["average_precision"] == pytest.approx(1.0)


# --- The check that makes the lengths trustworthy ---------------------------------------------------

def test_a_rebuilt_table_in_another_order_is_refused_with_the_row_that_proves_it(tmp_path):
    """The whole step rests on row i of the cache being row i of the training table. A silent
    mismatch would attribute every length to the wrong probability."""
    cache = write_cache(tmp_path / "lengths.csv.gz",
                        [(1, "Escherichia_coli", 120), (0, "Escherichia_coli", 900)])
    y = np.array([0, 1])  # the table has them the other way round
    groups = np.array(["Escherichia_coli", "Escherichia_coli"])

    with pytest.raises(SystemExit, match="row 0"):
        check_against_table(cache, y, groups)


def test_a_rebuilt_table_of_another_size_is_refused_before_anything_is_computed(tmp_path):
    cache = write_cache(tmp_path / "lengths.csv.gz", [(1, "Escherichia_coli", 120)])

    with pytest.raises(SystemExit, match="not the ones this run was built from"):
        check_against_table(cache, np.array([1, 0]), np.array(["Escherichia_coli"] * 2))


def test_the_species_has_to_agree_too_and_not_only_the_label(tmp_path):
    """Two species can carry the same label in the same position; only both together say that the
    FASTA files are the ones the table was built from."""
    cache = write_cache(tmp_path / "lengths.csv.gz",
                        [(1, "Escherichia_coli", 120), (1, "Bacillus_subtilis", 130)])

    with pytest.raises(SystemExit, match="row 1"):
        check_against_table(cache, np.array([1, 1]), np.array(["Escherichia_coli", "Vibrio_cholerae"]))


def test_a_cache_that_is_the_table_passes(tmp_path):
    cache = write_cache(tmp_path / "lengths.csv.gz",
                        [(1, "Escherichia_coli", 120), (0, "Bacillus_subtilis", 900)])

    check_against_table(cache, np.array([1, 0]), np.array(["Escherichia_coli", "Bacillus_subtilis"]))


# --- The distribution the manuscript never reports ---------------------------------------------------

def test_the_distribution_carries_the_two_shares_the_abstract_claim_rests_on():
    lengths = np.array([50, 80, 120, 250, 400, 1200])

    summary = distribution(lengths, "ncRNA")

    assert summary["n"] == 6
    assert summary["at_or_below_100"] == pytest.approx(2 / 6)
    assert summary["at_or_below_300"] == pytest.approx(4 / 6)
    assert summary["median"] == pytest.approx(185.0)
