"""Step 28 — the corrected resampled t-test behind Section 3.2's ordering.

A statistical test that is subtly wrong is worse than none: it would put a p value in the paper
that does not mean what the sentence beside it claims. These tests pin the one thing that makes
this test the right one — the variance correction for folds that share training data — the
direction of the comparison, and the multiplicity adjustment.
"""
import math

import pytest

from app.training.s28_algorithm_test import corrected_t, holm, overlap_ratio


# --- The correction itself ---------------------------------------------------------------------

def test_the_correction_is_the_one_the_folds_call_for():
    """Nadeau and Bengio replace var/k with (1/k + n_test/n_train) * var. With five equal folds
    the ratio is 1/4, so the corrected statistic is the naive one divided by sqrt((1/5 + 1/4) * 5)
    — about 1.5. Getting this factor wrong is how a borderline result becomes a significant one."""
    differences = [0.004, 0.006, 0.008, 0.007, 0.009]
    naive, _, corrected, _ = corrected_t(differences, 0.25)

    assert corrected == pytest.approx(naive / math.sqrt((1 / 5 + 0.25) * 5))
    assert abs(corrected) < abs(naive)


def test_the_corrected_p_value_is_never_the_optimistic_one():
    """The whole reason the correction exists: the paired t-test treats correlated folds as
    independent and reports a smaller p than the data support."""
    _, p_paired, _, p_corrected = corrected_t([0.004, 0.006, 0.008, 0.007, 0.009], 0.25)

    assert p_corrected > p_paired


def test_the_ratio_is_measured_from_the_folds_and_not_assumed():
    """Species-grouped folds are not of equal size. An equal five-fold gives exactly 1/4; a
    lopsided one does not, and the test must use what the folds actually were."""
    assert overlap_ratio([100, 100, 100, 100, 100]) == pytest.approx(0.25)
    assert overlap_ratio([400, 25, 25, 25, 25]) != pytest.approx(0.25)


def test_a_model_that_never_differs_is_refused_rather_than_divided_by_zero():
    with pytest.raises(SystemExit, match="identically"):
        corrected_t([0.0] * 5, 0.25)


# --- What the statistic says -------------------------------------------------------------------

def test_the_sign_follows_the_order_of_the_arguments():
    """``model_a`` minus ``model_b``: a positive statistic has to mean the first model scored
    higher, or every row of the table reads backwards."""
    _, _, corrected, _ = corrected_t([0.01] * 4 + [0.02], 0.25)
    assert corrected > 0

    _, _, flipped, _ = corrected_t([-0.01] * 4 + [-0.02], 0.25)
    assert flipped < 0


def test_a_consistent_but_tiny_margin_is_not_automatically_significant():
    """Five folds give four degrees of freedom. Winning all five is not by itself a result, which
    is exactly the gap between Section 3.2's old wording and what it may now claim."""
    _, _, _, p_corrected = corrected_t([1e-5, 2e-5, 1e-5, 9e-5, 2e-5], 0.25)
    assert p_corrected > 0.01


# --- Multiplicity ------------------------------------------------------------------------------

def test_holm_leaves_the_order_of_the_rows_alone():
    """The adjusted column is read beside its own row, so it must come back in the input order."""
    assert holm([0.04, 0.001, 0.02]) == pytest.approx([0.04, 0.003, 0.04])


def test_holm_never_lowers_a_p_value_and_never_passes_one():
    raw = [0.001, 0.2, 0.03, 0.5]
    adjusted = holm(raw)

    assert all(a >= r for a, r in zip(adjusted, raw))
    assert all(a <= 1.0 for a in adjusted)


def test_holm_is_monotone_in_the_ranking():
    """A larger raw p may never come back smaller than one that was already below it."""
    raw = [0.01, 0.02, 0.03, 0.04]
    adjusted = holm(raw)

    assert adjusted == sorted(adjusted)
