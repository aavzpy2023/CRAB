"""Step 8: the test FASTA may only hold species the run never trained on.

The whole value of this file is that claim, so it is what these tests check: a species absent from
the run's per-species table must not appear, the two classes must come out in the order the files
declare, and the answer key must line up with the records it answers for.
"""
import csv

import pytest

from app.training.s08_build_heldout import held_out_species, main, truth_path

HELD_OUT = ("Escherichia_coli", "Vibrio_cholerae")
TRAINED_ON = "Bacillus_subtilis"


def fasta(path, species, suffix, n, sequence="ACGTACGTACGT"):
    records = []
    for name in species:
        for i in range(n):
            records.append(f">ENSB:{name[:4]}{i}|{name}_gca_000001.ASM1v1.{suffix}\n{sequence}\n")
    path.write_text("".join(records))
    return path


@pytest.fixture
def run_dir(tmp_path):
    run = tmp_path / "full_20260101_0000"
    run.mkdir()
    with (run / "per_species_xgboost.csv").open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["group", "n_coding", "n_ncRNA", "f1"])
        for name in HELD_OUT:
            writer.writerow([name, 10, 10, 0.99])
    return run


def build(tmp_path, run, **kwargs):
    """Run the step over tiny FASTA and give back its two FASTA and their answer keys."""
    sample_out = tmp_path / "sample.fasta"
    full_out = tmp_path / "full.fasta"
    argv = [
        "--run", str(run),
        "--ncrna", str(fasta(tmp_path / "nc.fa", HELD_OUT + (TRAINED_ON,), "ncrna.fa_strain1.fa", 4)),
        "--coding", str(fasta(tmp_path / "cds.fa", HELD_OUT + (TRAINED_ON,), "cds.all.fa", 4)),
        "--sample-out", str(sample_out), "--full-out", str(full_out),
        "--n-per-class", str(kwargs.get("n_per_class", 4)),
        "--seed", str(kwargs.get("seed", 2027)),
    ]
    assert main(argv) == 0
    return sample_out, full_out


def headers(path):
    return [line[1:].strip() for line in path.read_text().splitlines() if line.startswith(">")]


def test_a_species_the_run_trained_on_never_reaches_the_test_fasta(tmp_path, run_dir):
    sample_out, full_out = build(tmp_path, run_dir)

    for path in (sample_out, full_out):
        assert headers(path), f"{path.name} came out empty"
        assert not [h for h in headers(path) if TRAINED_ON in h], (
            f"{path.name} holds sequences of {TRAINED_ON}, which the run trained on")


def test_the_ncrna_come_first_and_the_answer_key_follows_the_same_order(tmp_path, run_dir):
    sample_out, full_out = build(tmp_path, run_dir)

    for path in (sample_out, full_out):
        classes = ["ncRNA" if "ncrna" in h else "coding_protein" for h in headers(path)]
        assert classes == sorted(classes, key=["ncRNA", "coding_protein"].index), (
            f"{path.name} interleaves the classes instead of listing the ncRNA first")

        truth = list(csv.DictReader(truth_path(path).open()))
        assert [row["true_class"] for row in truth] == classes
        assert [row["id"] for row in truth] == [h.split("|")[0] for h in headers(path)]


def test_the_same_seed_draws_the_same_small_file(tmp_path, run_dir):
    first, _ = build(tmp_path, run_dir, n_per_class=3)
    drawn = first.read_text()
    second, _ = build(tmp_path, run_dir, n_per_class=3)

    assert second.read_text() == drawn


def test_a_run_without_a_per_species_table_is_refused(tmp_path):
    with pytest.raises(SystemExit):
        held_out_species(tmp_path, "xgboost")
