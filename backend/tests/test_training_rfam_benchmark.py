"""Step 14.1: the per-category counts of the Rfam set, and the provenance they depend on.

The family selection behind that set was never scripted, so the region table is the only record of
which families and categories went into it. Every count this step publishes is therefore only as
good as the join between that table and the FASTA, and the step is built to refuse rather than to
report when the join is broken. These tests pin the refusals and the arithmetic of the reduction
chain: regions, sequences after CD-HIT-EST, sequences excluded for similarity to training, retained.
"""
import json

import pandas as pd
import pytest

from app.training.s14_1_rfam_benchmark import counts_per_class, main, read_regions

CLASSES = {"sRNA": 3, "Cis-regulatory": 2, "CRISPR": 1, "Antisense": 1}


def region_rows():
    """One row per region, each with its family and category, as the co-author's table is shaped."""
    rows = []
    for rna_class, families in (("sRNA", ("RF00001", "RF00002", "RF00003")),
                                ("Cis-regulatory", ("RF00010", "RF00011")),
                                ("CRISPR", ("RF00020",)),
                                ("Antisense", ("RF00030",))):
        for family in families:
            for index in range(2):
                key = f"{family}_{index}"
                rows.append({"rfam_acc": family, "rfamseq_acc": f"AC{key}", "seq_start": "1",
                             "seq_end": "100", "bit_score": "50.0", "RNA_class": rna_class,
                             "esl_id": f"AC{key}.1/1-100"})
    return rows


def benchmark_files(root, kept=None, excluded=(), retained=None, extra_fasta=()):
    """The three artefacts the step reads, written small but with the real column names."""
    root.mkdir(parents=True, exist_ok=True)
    rows = region_rows()
    regions = root / "regiones.tsv"
    pd.DataFrame(rows).to_csv(regions, sep="\t", index=False)

    identifiers = [row["esl_id"] for row in rows] if kept is None else list(kept)
    identifiers = identifiers + list(extra_fasta)
    fasta = root / "benchmark.fa"
    fasta.write_text("".join(f">{name} some description here\nACGT\n" for name in identifiers))

    excluded_file = root / "excluidas.txt"
    excluded_file.write_text("".join(f"{name}\n" for name in excluded))

    paths = [regions, fasta, excluded_file]
    if retained is not None:
        retained_file = root / "retenidas.fa"
        retained_file.write_text("".join(f">{name} d\nACGT\n" for name in retained))
        paths.append(retained_file)
    return paths


def run_step(tmp_path, **kwargs):
    paths = benchmark_files(tmp_path / "in", **kwargs)
    out = tmp_path / "out"
    argv = ["--regions", str(paths[0]), "--fasta", str(paths[1]), "--excluded", str(paths[2]),
            "--out", str(out)]
    argv += ["--retained", str(paths[3])] if len(paths) > 3 else ["--retained", str(out / "none.fa")]
    assert main(argv) == 0
    return (pd.read_csv(out / "rfam_benchmark_counts.csv"),
            json.loads((out / "rfam_benchmark_meta.json").read_text()))


def test_every_category_is_counted_and_the_reduction_chain_adds_up(tmp_path):
    rows = region_rows()
    kept = [row["esl_id"] for row in rows if row["rfam_acc"] != "RF00020"]
    excluded = kept[:3]
    frame, meta = run_step(tmp_path, kept=kept, excluded=excluded)

    by_class = frame.set_index("rna_class")
    assert set(by_class.index) == set(CLASSES) | {"TOTAL"}
    for rna_class, families in CLASSES.items():
        assert by_class.loc[rna_class, "families"] == families
        assert by_class.loc[rna_class, "regions"] == families * 2

    # CRISPR was dropped whole by the clustering, which is the case the section's "no CRISPR
    # sequences were misclassified" claim rests on, so it must survive as a zero and not vanish.
    assert by_class.loc["CRISPR", "sequences_after_cdhit"] == 0
    assert by_class.loc["CRISPR", "families_after_cdhit"] == 0

    classes_only = frame[frame["rna_class"] != "TOTAL"]
    for column in ("regions", "sequences_after_cdhit", "excluded_similar_to_training", "retained"):
        assert classes_only[column].sum() == by_class.loc["TOTAL", column]
    assert (classes_only["retained"] == classes_only["sequences_after_cdhit"]
            - classes_only["excluded_similar_to_training"]).all()
    assert meta["sequences_after_cdhit"] == len(kept)
    assert meta["excluded_similar_to_training"] == len(excluded)
    assert meta["retained"] == len(kept) - len(excluded)


def test_a_sequence_whose_category_is_not_on_record_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="absent from"):
        run_step(tmp_path, extra_fasta=("NOTINTABLE.1/1-100",))


def test_an_exclusion_list_from_another_set_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="not in"):
        run_step(tmp_path, excluded=("ACRF00001_0.1/1-100", "SOMEWHEREELSE.1/1-100"))


def test_a_retained_fasta_that_disagrees_with_the_exclusion_is_refused(tmp_path):
    rows = region_rows()
    kept = [row["esl_id"] for row in rows]
    with pytest.raises(SystemExit, match="disagree"):
        run_step(tmp_path, kept=kept, excluded=kept[:2], retained=kept)


def test_a_repeated_region_is_refused_so_no_sequence_is_counted_twice(tmp_path):
    root = tmp_path / "in"
    root.mkdir(parents=True)
    rows = region_rows()
    regions = root / "regiones.tsv"
    pd.DataFrame(rows + rows[:1]).to_csv(regions, sep="\t", index=False)
    with pytest.raises(SystemExit, match="repeats"):
        read_regions(regions)


def test_the_meta_names_the_difference_with_the_manuscript(tmp_path):
    _, meta = run_step(tmp_path, excluded=("ACRF00001_0.1/1-100",))
    assert meta["unexplained_difference"] == meta["regions_in_table"] - meta["reported_before_cdhit"]
    assert meta["rfam_release"] == "15.1"
    # The one parameter that was never recorded anywhere must stay visibly absent, not be guessed.
    assert meta["cdhit"]["word_size"] is None and meta["cdhit"]["version"] is None
    for source in meta["sources"].values():
        assert len(source["sha256"]) == 64 and source["bytes"] > 0


def test_families_after_clustering_are_counted_on_the_surviving_sequences(tmp_path):
    rows = region_rows()
    table = pd.DataFrame(rows)
    one_per_family = {row["esl_id"] for row in rows if row["esl_id"].endswith("_0.1/1-100")}
    frame = counts_per_class(table, one_per_family, set())
    total = frame.set_index("rna_class").loc["TOTAL"]
    assert total["sequences_after_cdhit"] == len(one_per_family)
    assert total["families_after_cdhit"] == table["rfam_acc"].nunique()
