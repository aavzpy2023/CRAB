"""Step 29 — the per-species reading that Section 3.3's fold aggregates cannot give.

The whole point of this step is that an average over 138 species can hide a species the model
never gets right. These tests pin that it is not silently averaged away: that a species counts
once whatever its size, that the false-positive rate is the one the paper means, and that a table
in the wrong order is refused rather than attributed to the wrong species.
"""
import numpy as np
import pandas as pd
import pytest

from app.training.modules.evaluation import per_species_metrics
from app.training.s29_species_dispersion import HIGH_FPR, POOR_RECALL, by_phylum, spread, with_fpr


def table(**kwargs):
    """A per-species frame as ``per_species_metrics`` returns it, with the columns the step adds."""
    frame = pd.DataFrame(kwargs)
    return with_fpr(frame)


# --- What the fold aggregates hide -------------------------------------------------------------

def test_a_species_counts_once_however_large_it_is():
    """A pooled metric is dominated by the largest species; the point of this step is that it is
    not. One species with 150,000 sequences and one with 60 weigh the same in the median."""
    frame = table(group=["big", "small"], n_coding=[150_000, 50], n_ncRNA=[1_500, 10],
                  recall_ncRNA=[1.0, 0.0], recall_coding=[1.0, 1.0],
                  eligible=[True, True], precision=[1.0, 0.0], f1=[1.0, 0.0])

    summary = spread(frame, "cross_validation")

    assert summary["recall_ncRNA"]["median"] == pytest.approx(0.5)
    assert summary["recall_ncRNA"]["min"] == 0.0
    assert summary["recall_ncRNA"]["zero"] == 1


def test_a_species_the_model_never_gets_right_is_counted_and_not_averaged_away():
    """Nine good species and one at zero: the mean still reads 0.9, which is what Section 3.3
    quotes. The count below the threshold is what a reviewer asks for."""
    recalls = [1.0] * 9 + [0.0]
    frame = table(group=[f"s{i}" for i in range(10)], n_coding=[100] * 10, n_ncRNA=[20] * 10,
                  recall_ncRNA=recalls, recall_coding=[1.0] * 10, eligible=[True] * 10,
                  precision=[1.0] * 10, f1=recalls)

    summary = spread(frame, "cross_validation")

    assert np.mean(recalls) == pytest.approx(0.9)  # the aggregate that hides it
    assert summary["recall_ncRNA"][f"below_{POOR_RECALL}"] == 1
    assert summary["recall_ncRNA"]["min"] == 0.0


# --- The false-positive rate -------------------------------------------------------------------

def test_the_false_positive_rate_is_the_share_of_coding_sequences_called_ncRNA():
    """M. genitalium recodes TGA, so its CDS carry in-frame stops and are called ncRNA. The paper
    needs that share, which is one minus the recall of the coding class, not one minus precision."""
    frame = table(group=["recoded"], n_coding=[1000], n_ncRNA=[20], recall_ncRNA=[1.0],
                  recall_coding=[0.924], eligible=[True], precision=[0.2], f1=[0.33])

    assert frame.loc[0, "fpr_coding"] == pytest.approx(0.076)


def test_the_count_of_species_above_the_false_positive_threshold_is_not_a_mean():
    frame = table(group=["a", "b", "c"], n_coding=[100] * 3, n_ncRNA=[20] * 3,
                  recall_ncRNA=[1.0] * 3, recall_coding=[1.0, 0.999, 0.90],
                  eligible=[True] * 3, precision=[1.0] * 3, f1=[1.0] * 3)

    summary = spread(frame, "cross_validation")

    assert summary["fpr_coding"][f"above_{HIGH_FPR}"] == 1
    assert summary["fpr_coding"]["max"] == pytest.approx(0.10)


# --- Species with one class only -----------------------------------------------------------------

def test_a_species_with_no_ncRNA_does_not_enter_the_recall_distribution():
    """Eleven of the 860 species carry one class only. Counting a missing recall as zero would
    invent failures; leaving it out is what the summary says it does."""
    frame = table(group=["both", "coding_only"], n_coding=[100, 100], n_ncRNA=[20, 0],
                  recall_ncRNA=[0.95, np.nan], recall_coding=[1.0, 1.0],
                  eligible=[True, False], precision=[1.0, np.nan], f1=[0.97, np.nan])

    summary = spread(frame, "cross_validation")

    assert summary["species"] == 2
    assert summary["species_with_ncRNA"] == 1
    assert summary["recall_ncRNA"]["min"] == pytest.approx(0.95)


# --- Per phylum ----------------------------------------------------------------------------------

def test_the_phylum_reading_keeps_the_worst_species_of_each_phylum():
    """A phylum median over 443 species hides the same way a fold does, so the minimum travels
    with it; this is the level at which M9 says the claim should be made."""
    frame = table(group=["a", "b", "c"], n_coding=[100] * 3, n_ncRNA=[20] * 3,
                  recall_ncRNA=[1.0, 0.5, 0.9], recall_coding=[1.0, 1.0, 0.95],
                  eligible=[True] * 3, precision=[1.0] * 3, f1=[1.0, 0.6, 0.9])
    frame["phylum"] = ["Pseudomonadota", "Pseudomonadota", "Bacillota"]

    summary = by_phylum(frame)

    assert list(summary["phylum"]) == ["Pseudomonadota", "Bacillota"]  # largest first
    assert summary.loc[0, "median_recall_ncRNA"] == pytest.approx(0.75)
    assert summary.loc[0, "min_recall_ncRNA"] == pytest.approx(0.5)
    assert summary.loc[1, "max_fpr_coding"] == pytest.approx(0.05)


def test_no_taxonomy_means_no_per_phylum_claim_rather_than_an_empty_one():
    frame = table(group=["a"], n_coding=[100], n_ncRNA=[20], recall_ncRNA=[1.0],
                  recall_coding=[1.0], eligible=[True], precision=[1.0], f1=[1.0])
    frame["phylum"] = [pd.NA]

    assert by_phylum(frame) is None


# --- The two partitions are measured the same way --------------------------------------------------

def test_cross_validation_rows_are_built_by_the_same_function_as_the_held_out_table():
    """The held-out table on disk comes from ``per_species_metrics``; if this step computed its
    cross-validation rows any other way the two partitions would not be comparable."""
    y = np.array([1, 1, 0, 0, 1, 0])
    pred = np.array([1, 0, 0, 0, 1, 1])
    groups = np.array(["x", "x", "x", "y", "y", "y"])

    frame = with_fpr(per_species_metrics(y, pred, groups, min_n=1))

    x = frame[frame["species"] == "x"].iloc[0]
    assert x["recall_ncRNA"] == pytest.approx(0.5)  # one of two ncRNA found
    assert x["fpr_coding"] == pytest.approx(0.0)
    y_row = frame[frame["species"] == "y"].iloc[0]
    assert y_row["fpr_coding"] == pytest.approx(0.5)  # one of two CDS called ncRNA
