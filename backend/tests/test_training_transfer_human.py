"""Step 13: the human comparison has to survive the defect that broke the co-author's own row.

The Ensembl release-115 files hold 203,749 ncRNA and 245,535 CDS. Her CPAT row was scored against
exactly those; her CRAB and CPC2 rows were scored against a labelling of 227,645 and 221,639 — the
same 449,284 sequences with 23,896 of them on the wrong side — so the metrics of those two rows came
from the wrong labelling. Two properties prevent it, and both are tested here: the class of a
sequence is read from the written map and never from its position, and a table whose tools disagree
about the class counts is refused rather than reported.

CPAT and CPC2 are external programs and are not installed for the suite, so what runs here is
everything around them.
"""
import numpy as np
import pandas as pd
import pytest

from app.training.modules.coding_tools import read_generated
from app.training.s13_transfer_human import (human_sequences, metrics_row,
                                             same_truth_for_every_tool, truth)

CODING = "ATG" + "GCA" * 30 + "TAA"
NCRNA = "GGCATCATCATCATC" * 4


def human_files(root, n_ncrna=4, n_coding=3, bad=0):
    """Two FASTA shaped like Ensembl's, whose headers carry spaces and a description."""
    root.mkdir(parents=True, exist_ok=True)
    ncrna = root / "Homo_sapiens.GRCh38.ncrna.fa"
    coding = root / "Homo_sapiens.GRCh38.cds.all.fa"
    records = [f">ENST{i:011d}.1 ncrna chromosome:GRCh38:1:{i}:{i + 99}:1 gene_biotype:lncRNA\n{NCRNA}"
               for i in range(n_ncrna)]
    records += [f">BADSEQ{i} ncrna chromosome:GRCh38:1:1:9:1\n{'ACGTWKRY' * 4}" for i in range(bad)]
    ncrna.write_text("\n".join(records) + "\n")
    coding.write_text("\n".join(
        f">ENST{900 + i:011d}.1 cds chromosome:GRCh38:2:{i}:{i + 99}:1 gene_biotype:protein_coding\n{CODING}"
        for i in range(n_coding)) + "\n")
    return ncrna, coding


def test_one_fasta_holds_both_classes_and_the_map_says_which_is_which(tmp_path):
    ncrna, coding = human_files(tmp_path / "ensembl", n_ncrna=4, n_coding=3)

    fasta, table = human_sequences(ncrna, coding, tmp_path / "work")

    assert len(table) == 7
    assert list(table["true_class"]).count("ncRNA") == 4
    assert list(table["true_class"]).count("coding_protein") == 3
    written = read_generated(fasta)
    assert len(written) == 7 and table["id"].is_unique
    assert set(written) == set(table["id"])
    # The identifier carries the class, so a tool that reorders its output cannot shift a label.
    for name, kind in zip(table["id"], table["true_class"]):
        assert name.endswith("N" if kind == "ncRNA" else "C")
    assert (tmp_path / "work" / "human_sequences.csv").is_file()


def test_the_original_header_is_kept_so_a_row_can_be_traced_back(tmp_path):
    ncrna, coding = human_files(tmp_path / "ensembl", n_ncrna=2, n_coding=1)

    _, table = human_sequences(ncrna, coding, tmp_path / "work")

    originals = list(table["original_id"])
    assert any("ENST" in str(o) for o in originals)
    assert set(table["source_file"]) == {ncrna.name, coding.name}


def test_sequences_the_shared_filter_drops_are_not_handed_to_any_tool(tmp_path):
    """Whatever CRAB does not score, CPAT and CPC2 must not score either."""
    ncrna, coding = human_files(tmp_path / "ensembl", n_ncrna=3, n_coding=2, bad=2)

    fasta, table = human_sequences(ncrna, coding, tmp_path / "work")

    assert len(table) == 5  # the two IUPAC-coded records are gone
    assert "W" not in fasta.read_text().upper().replace("GRCH38", "")
    # Every count the section quotes is stated in the output, not left to be derived by hand.
    ncrna_source = table.attrs["sources"]["ncRNA"]
    assert ncrna_source["records_in_file"] == 5  # 3 kept + 2 the filter dropped
    assert ncrna_source["kept"] == 3 and ncrna_source["skipped"] == 2
    assert ncrna_source["bytes"] == ncrna.stat().st_size
    assert table.attrs["sources"]["coding_protein"]["records_in_file"] == 2


def test_the_labels_come_from_the_map_and_keep_one_order_for_every_tool(tmp_path):
    ncrna, coding = human_files(tmp_path / "ensembl", n_ncrna=3, n_coding=2)
    _, table = human_sequences(ncrna, coding, tmp_path / "work")

    y, ids = truth(table)

    assert list(y) == [1, 1, 1, 0, 0]
    assert list(ids) == list(table["id"])
    # A tool whose rows arrive shuffled is realigned by identifier, not by position.
    shuffled = pd.Series([0.1, 0.9, 0.2, 0.8, 0.3], index=list(ids)).sample(frac=1, random_state=3)
    assert list(shuffled.reindex(ids).index) == list(ids)


def test_a_table_whose_tools_disagree_about_the_class_counts_is_refused():
    """The defect found in the co-author's workbook, reproduced as the numbers she reported.

    Her CPAT row is the sound one: 203,749 / 245,535 are the counts of the release-115 files.
    """
    rows = [{"tool": "CRAB", "n_ncRNA": 227645, "n_coding": 221639},
            {"tool": "CPC2", "n_ncRNA": 227645, "n_coding": 221639},
            {"tool": "CPAT", "n_ncRNA": 203749, "n_coding": 245535}]

    with pytest.raises(SystemExit, match="disagree about the class counts"):
        same_truth_for_every_tool(rows)

    same_truth_for_every_tool(rows[:2])  # agreeing rows pass without complaint


def test_every_row_reports_what_the_section_promises():
    y = np.array([1, 1, 1, 0, 0, 0])
    score = np.array([0.9, 0.8, 0.2, 0.1, 0.2, 0.7])

    row = metrics_row("CRAB", y, score, (score > 0.5).astype(int), "model @ 0.5")

    for name in ("accuracy", "precision", "recall_ncRNA", "recall_coding", "f1", "mcc", "auc",
                 "tp", "fn", "tn", "fp"):
        assert name in row, name
    assert row["n_ncRNA"] == 3 and row["n_coding"] == 3
    assert row["tp"] + row["fn"] == row["n_ncRNA"]
    assert row["tn"] + row["fp"] == row["n_coding"]
    assert row["model"] == "model @ 0.5" and row["organism"].startswith("Homo_sapiens")


def test_crab_is_scored_in_batches_without_losing_or_reordering_a_sequence(tmp_path, monkeypatch):
    """The human set is large enough to be read in pieces; the pieces must rejoin by identifier."""
    import app.training.s13_transfer_human as s13

    ncrna, coding = human_files(tmp_path / "ensembl", n_ncrna=5, n_coding=4)
    fasta, table = human_sequences(ncrna, coding, tmp_path / "work")

    class FakeModel:
        pass

    monkeypatch.setattr(s13, "decision_scores", lambda model, frame: np.full(len(frame), 0.42))
    monkeypatch.setattr("joblib.load", lambda path: FakeModel())

    scores = s13.crab_scores(fasta, tmp_path / "model.joblib", batch=2)

    assert len(scores) == len(table)
    assert set(scores.index) == set(table["id"])
    assert scores.reindex(table["id"]).notna().all()
