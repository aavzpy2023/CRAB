"""Step 25 — the frame-robustness table that states CRAB's input contract.

The table's whole argument is a contrast between two kinds of edit: one that moves the 5' end
without breaking the reading frame, and one that breaks it. These tests hold that contrast up, and
guard the two things that would quietly falsify every number in it — a fast codon extractor that
stops agreeing with the one the application uses, and a random draw that depends on where a
condition sits in the list.
"""
import numpy as np
import pandas as pd
import pytest

from app.training.s25_frame_robustness import (Condition, check_extractor, codon_frequencies,
                                               conditions, generator, measure, reverse_complement,
                                               score, window)
from app.utils.feature_extraction import KMER_KEYS, extract_3mers

STOPS = ("TAA", "TAG", "TGA")


# --- The extractor the table is computed with -------------------------------------------------

@pytest.mark.parametrize("sequence", [
    "ATGGCATAA",
    "ATGGCATA",            # length not a multiple of three: the trailing partial codon is dropped
    "ATGNCATAA",           # an ambiguity code still counts in the denominator, not the numerator
    "AT",                  # shorter than one codon
    "",
    "atggcataa",           # the reference upper-cases before counting
    "AUGGCAUAA",           # and turns RNA into DNA
])
def test_the_fast_extractor_agrees_with_the_one_the_application_uses(sequence):
    """A feature is defined by ``extract_3mers``; this step only computes it faster.

    Every row of the table rests on the two agreeing, the odd lengths and ambiguity codes included,
    because the transformations deliberately produce sequences whose length is not a multiple of
    three.
    """
    fast = codon_frequencies(sequence.upper().replace("U", "T"))
    reference = np.asarray(extract_3mers(sequence, KMER_KEYS), dtype=np.float32)
    assert np.allclose(fast, reference, atol=1e-6)


def test_a_disagreeing_extractor_stops_the_step_instead_of_being_reported(monkeypatch):
    """A silent mismatch would move every number in the table, so it has to be fatal."""
    monkeypatch.setattr("app.training.s25_frame_robustness.extract_3mers",
                        lambda sequence, keys=None: [0.0] * 64)
    with pytest.raises(SystemExit, match="disagrees with extract_3mers"):
        check_extractor(["ATG" + "GCA" * 10 + "TAA"] * 5)


# --- The draws behind the random conditions ----------------------------------------------------

def test_each_condition_draws_from_its_own_generator():
    """Two conditions must not share a stream, or the list's order would decide the numbers."""
    a = generator(2027, "drop 1 nt").integers(0, 4, 20)
    b = generator(2027, "drop 2 nt").integers(0, 4, 20)
    assert not np.array_equal(a, b)


def test_the_same_condition_draws_the_same_numbers_whatever_else_is_computed():
    """What makes the table extensible: a new row must not move the rows already published."""
    first = generator(2027, "CDS only: append 100 random nt 3'").integers(0, 4, 20)
    generator(2027, "something computed in between").integers(0, 4, 500)
    again = generator(2027, "CDS only: append 100 random nt 3'").integers(0, 4, 20)
    assert np.array_equal(first, again)


# --- What each transformation does to which class ----------------------------------------------

def test_a_coding_only_condition_leaves_the_ncrna_untouched():
    """Half the rows transform only the CDS, so that the ncRNA recall column stays comparable."""
    condition = Condition("x", "offset", lambda s, _rng: "AAA" + s, coding_only=True)
    out = condition.apply(["CCC", "GGG"], np.array([0, 1]), seed=2027)
    assert out == ["AAACCC", "GGG"]


def test_the_reference_row_scores_the_sequences_as_they_are():
    """It has to reproduce the External Validation section, so it may not touch its input."""
    reference = conditions()[0]
    assert reference.family == "reference"
    assert reference.apply(["ATGGCATAA"], np.array([0]), seed=2027) == ["ATGGCATAA"]


def test_an_in_frame_window_starts_on_a_codon_boundary():
    """The in-frame and random window rows differ only here, and that difference is the finding."""
    sequence = "".join("ACG" for _ in range(200))
    for seed in range(20):
        piece = window(sequence, 300, generator(seed, "w"), in_frame=True)
        assert sequence.index(piece) % 3 == 0
        assert len(piece) == 300


def test_a_window_longer_than_the_sequence_returns_it_whole():
    """The external set holds ncRNA well under 300 nt; they must not be dropped from the table."""
    assert window("ATGGCATAA", 300, generator(0, "w")) == "ATGGCATAA"


def test_the_reverse_complement_is_the_reverse_complement():
    assert reverse_complement("ATGGCATAA") == "TTATGCCAT"


# --- The contrast the table exists to show ------------------------------------------------------

class ScoreByInFrameStop:
    """Calls a sequence ncRNA when it reads an internal in-frame stop.

    Not the real model, but it depends on the frame the same way, which is what the table measures.
    Written against the features rather than the sequence, so it is scored through the step's own
    path: an in-frame stop raises the TAA, TAG and TGA frequencies the extractor reports.
    """

    def predict_proba(self, X):
        stop_share = X[list(STOPS)].to_numpy().sum(axis=1)
        score = np.clip(stop_share * 20, 0.0, 1.0)
        return np.column_stack([1 - score, score])


def coding_like(n):
    """Stop-free in frame 0, full of stops one nucleotide over: a real CDS read correctly.

    ``GTAACC`` gives GTA and ACC in frame 0 and a TAA at every repeat in frame 1, which is the
    asymmetry a coding sequence really has. The terminal stop of a true CDS is left out because the
    scorer above, unlike the rule in the manuscript, does not exclude the last codon.
    """
    return ["ATG" + "GTAACC" * 20 for _ in range(n)]


def ncrna_like(n):
    return ["TAAGCCTGA" + "ACGTTT" * 15 for _ in range(n)]


def frame_metrics(condition, sequences, y, species, seed=2027):
    scored = score(ScoreByInFrameStop(), condition.apply(sequences, y, seed))
    summary, _ = measure(condition, scored, y, species, threshold=0.5)
    return summary


def test_breaking_the_frame_collapses_the_result_and_keeping_it_does_not():
    """The finding in one test: ±1 nt destroys the call, ±3 nt moves the same end and does not.

    This is what the table is for. If a future change to the conditions made the two edits behave
    alike, the table would no longer separate "fragile model" from "model that requires a frame",
    and the paper's scope sentence would rest on nothing.
    """
    sequences = coding_like(30) + ncrna_like(30)
    y = np.array([0] * 30 + [1] * 30)
    species = np.array(["Genus species"] * 60)
    by_name = {c.name: c for c in conditions()}

    reference = frame_metrics(by_name["as given"], sequences, y, species)
    broken = frame_metrics(by_name["drop 1 nt 5' (both classes)"], sequences, y, species)
    kept = frame_metrics(by_name["drop 3 nt 5' (both classes, frame kept)"], sequences, y, species)

    assert reference["f1_pooled"] > 0.95
    assert reference["cds_called_ncrna_pct"] < 5
    assert broken["cds_called_ncrna_pct"] > 90, "a 1-nt shift must put the CDS in the ncRNA class"
    assert kept["f1_pooled"] > 0.95, "dropping a whole codon keeps the frame, so it keeps the result"


def test_the_percentage_columns_are_the_confusion_counts_and_not_a_second_opinion():
    """``cds_called_ncrna_pct`` is read straight off the same metrics the other columns come from."""
    sequences = coding_like(20) + ncrna_like(10)
    y = np.array([0] * 20 + [1] * 10)
    species = np.array(["Genus species"] * 30)
    condition = conditions()[0]

    scored = score(ScoreByInFrameStop(), sequences)
    summary, per_species = measure(condition, scored, y, species, threshold=0.5)
    row = pd.DataFrame(per_species).iloc[0]

    assert summary["cds_called_ncrna_pct"] == pytest.approx(100 * row["fp"] / (row["fp"] + row["tn"]))
    assert summary["ncrna_recall_pct"] == pytest.approx(100 * row["tp"] / (row["tp"] + row["fn"]))
    assert summary["n"] == 30


def test_a_species_with_only_one_class_is_left_out_of_the_mean():
    """Four external species have no CDS download; averaging an undefined F1 over them would lie."""
    sequences = ncrna_like(10) + coding_like(10) + ncrna_like(10)
    y = np.array([1] * 10 + [0] * 10 + [1] * 10)
    species = np.array(["Both classes"] * 20 + ["Only ncRNA"] * 10)

    scored = score(ScoreByInFrameStop(), sequences)
    summary, per_species = measure(conditions()[0], scored, y, species, threshold=0.5)

    assert summary["species_measured"] == 1
    assert [row["species"] for row in per_species] == ["Both classes"]


# --- The list of conditions itself --------------------------------------------------------------

def test_the_conditions_the_tools_are_scored_on_exist_under_those_exact_names():
    """``TOOL_CONDITIONS`` names them as strings, so a renamed condition must fail here, loudly."""
    from app.training.s25_frame_robustness import TOOL_CONDITIONS

    names = {c.name for c in conditions()}
    assert set(TOOL_CONDITIONS) <= names, set(TOOL_CONDITIONS) - names
    assert "as given" in TOOL_CONDITIONS, "without the reference row the tool rows cannot be read"


def test_the_fasta_written_for_the_tools_keeps_the_order_of_the_table(tmp_path):
    """CPAT and CPC2 both rewrite headers, so the row order is the only thing tying a score back."""
    from app.training.s25_frame_robustness import write_transformed_fasta

    path = tmp_path / "c.fasta"
    ids = write_transformed_fasta(["AAA", "CCC", "GGG"], np.array([1, 0, 1]), path)

    assert len(ids) == 3 and len(set(ids)) == 3
    written = path.read_text().splitlines()
    assert written[1::2] == ["AAA", "CCC", "GGG"]
    assert [name.lstrip(">") for name in written[0::2]] == list(ids)


def test_cpat_is_read_at_the_cutoff_of_the_published_comparison(tmp_path):
    """A second cutoff from a second cross-validation would make CPAT's reference row disagree with
    the published table for a reason that has nothing to do with the frame."""
    import json

    from app.training.s25_frame_robustness import cpat_cutoff_of_record

    assert cpat_cutoff_of_record(None) is None
    assert cpat_cutoff_of_record(tmp_path) is None, "a run without step 12 must not invent one"

    step12 = tmp_path / "s12_compare_tools_cpc2_cpat"
    step12.mkdir()
    (step12 / "external_comparison_meta.json").write_text(
        json.dumps({"tools": {"CPAT": {"cutoff": 0.411}, "CPC2": {"model": "pre-built"}}}))
    assert cpat_cutoff_of_record(tmp_path) == pytest.approx(0.411)


def test_every_family_the_table_reports_is_present_and_named_once():
    """The paper quotes one representative row per family, so a missing family is a missing claim."""
    rows = conditions()
    assert {c.family for c in rows} == {"reference", "offset", "flank", "window", "strand"}
    assert len({c.name for c in rows}) == len(rows), "a repeated name would overwrite a row"
    assert sum(c.family == "reference" for c in rows) == 1
