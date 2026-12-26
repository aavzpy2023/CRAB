"""Step 31: Popcorn on the external set, and the splitting that lets a serial tool use many cores.

Popcorn is not installed by this project and is not a dependency, so every test here runs a stand-in
that reproduces its documented interface: ``-f`` in, ``-o`` out, and a tab-separated table of
``Sequence ID``, ``Coding Probability`` and ``Prediction`` with the identifier padded.
"""
import json
import os
import sys
import subprocess
import tempfile
import textwrap
from pathlib import Path

import pandas as pd
import pytest

from app.training.modules.coding_tools import parse_popcorn, popcorn_scores, split_fasta
from app.training.s31_popcorn_comparison import main

#: Two species, each with one ncRNA and one coding sequence. The identifiers are step 12's.
SEQUENCES = {
    "X000001N": ("Aquifex_aeolicus", "ncRNA", "ACGTACGTAC"),
    "X000002C": ("Aquifex_aeolicus", "coding_protein", "ATGAAACCCGGGTAA"),
    "X000003N": ("Vibrio_cholerae", "ncRNA", "TTTTACGTAC"),
    "X000004C": ("Vibrio_cholerae", "coding_protein", "ATGCCCAAAGGGTAA"),
}

#: What the stand-in answers: coding probability per identifier. The ncRNA ones are low, so the
#: step's inversion (ncRNA score = 1 - coding probability) has a direction to get wrong.
ANSWERS = {"X000001N": 0.10, "X000002C": 0.90, "X000003N": 0.20, "X000004C": 0.80}


def fake_popcorn(home: Path, answers=None, pad: int = 11) -> Path:
    """A stand-in for Popcorn.py with its flags, its padding and its output columns."""
    home.mkdir(parents=True, exist_ok=True)
    (home / "DataFiles").mkdir(exist_ok=True)
    for shipped in ("model.all.pickle", "genome.all.pickle"):
        (home / "DataFiles" / shipped).write_bytes(b"not a real pickle")
    table = json.dumps(dict(answers if answers is not None else ANSWERS))
    (home / "Popcorn.py").write_text(textwrap.dedent(f'''
        import os, sys
        ANSWERS = {table}
        PAD = {pad}
        flags = dict(zip(sys.argv[1::2], sys.argv[2::2]))
        # Popcorn is run from its own directory, so a relative path here would be resolved against
        # that directory. Refusing one is the contract the real tool failed on, on 2026-12-26.
        for flag, value in flags.items():
            assert os.path.isabs(value), flag + " was given a relative path: " + value
        names = []
        for line in open(flags["-f"]):
            if line.startswith(">"):
                names.append(line[1:].strip())
        with open(flags["-o"], "w") as out:
            out.write("Sequence ID\\tCoding Probability\\tPrediction\\n")
            for name in names:
                probability = ANSWERS.get(name, 0.5)
                label = "CODING" if probability >= 0.5 else "NONCODING"
                out.write(name.ljust(PAD) + "\\t" + str(probability) + "\\t" + label + "\\n")
        print("Popcorn finished")
    ''').lstrip(), encoding="utf-8")
    return home


@pytest.fixture
def run(tmp_path):
    """A run folder carrying what step 12 and step 7 leave behind."""
    twelve = tmp_path / "s12_compare_tools_cpc2_cpat"
    twelve.mkdir(parents=True)
    fasta = "".join(f">{name}\n{row[2]}\n" for name, row in SEQUENCES.items())
    (twelve / "external_sequences.fasta").write_text(fasta, encoding="utf-8")
    pd.DataFrame([{"id": name, "species": row[0], "true_class": row[1]}
                  for name, row in SEQUENCES.items()]).to_csv(
        twelve / "external_sequences.csv", index=False)
    seven = tmp_path / "s07_validate_external"
    seven.mkdir()
    pd.DataFrame([{"species": "Aquifex_aeolicus", "seen_in_training": False},
                  {"species": "Vibrio_cholerae", "seen_in_training": True}]).to_csv(
        seven / "external_validation.csv", index=False)
    return tmp_path


def scored(run) -> pd.DataFrame:
    return pd.read_csv(run / "s31_popcorn_comparison" / "popcorn_comparison.csv").set_index("species")


def test_every_record_survives_the_split(tmp_path):
    fasta = tmp_path / "many.fasta"
    fasta.write_text("".join(f">S{n}\nACGT{n}\n" for n in range(7)), encoding="utf-8")
    pieces = split_fasta(fasta, 3, tmp_path / "parts")
    assert len(pieces) == 3
    names = [line for piece in pieces for line in piece.read_text().splitlines()
             if line.startswith(">")]
    assert sorted(names) == sorted(f">S{n}" for n in range(7))
    for piece in pieces:  # no record is cut in half
        lines = piece.read_text().splitlines()
        assert len(lines) % 2 == 0 and all(lines[i].startswith(">") for i in range(0, len(lines), 2))


def test_more_parts_than_records_writes_no_empty_part(tmp_path):
    fasta = tmp_path / "few.fasta"
    fasta.write_text(">A\nACGT\n>B\nTTTT\n", encoding="utf-8")
    pieces = split_fasta(fasta, 48, tmp_path / "parts")
    assert len(pieces) == 2 and all(piece.read_text().strip() for piece in pieces)


def test_the_padded_identifier_and_the_header_are_read_back(tmp_path):
    out = tmp_path / "popcorn.tsv"
    out.write_text("Sequence ID\tCoding Probability\tPrediction\n"
                   "X000001N   \t0.1234\tNONCODING\n"
                   "Warning: sequence X000002C does not appear to be a valid genomic sequence\n"
                   "X000002C   \t0.9\tCODING\n", encoding="utf-8")
    table = parse_popcorn(out)
    assert list(table.index) == ["X000001N", "X000002C"]
    assert table.loc["X000001N", "coding_probability"] == pytest.approx(0.1234)
    assert table.loc["X000002C", "label"] == "CODING"


@pytest.mark.parametrize("jobs", [1, 4])
def test_the_number_of_jobs_does_not_change_the_answer(tmp_path, run, jobs):
    home = fake_popcorn(tmp_path / "popcorn")
    answer = popcorn_scores(run / "s12_compare_tools_cpc2_cpat" / "external_sequences.fasta",
                            tmp_path / f"work{jobs}", home, "python3", jobs)
    assert dict(answer["coding_probability"].round(4)) == ANSWERS


def test_the_step_turns_the_coding_probability_round(tmp_path, run):
    """Popcorn scores how coding a sequence is; the positive class of the paper is ncRNA."""
    home = fake_popcorn(tmp_path / "popcorn")
    assert main(["--run", str(run), "--popcorn-home", str(home), "--jobs", "2",
                 "--external-dir", str(tmp_path / "unused")]) == 0
    table = scored(run)
    # Every call is right under this stand-in, so each species scores 1.0 and the AUC is defined.
    assert table.loc["Aquifex_aeolicus", "f1"] == pytest.approx(1.0)
    assert table.loc["Aquifex_aeolicus", "auc"] == pytest.approx(1.0)
    assert table.loc["Aquifex_aeolicus", "tp"] == 1 and table.loc["Aquifex_aeolicus", "fp"] == 0
    assert set(table["tool"]) == {"Popcorn"}


def test_a_coding_call_on_an_ncrna_is_counted_against_popcorn(tmp_path, run):
    """The direction is checked by making the tool wrong on purpose."""
    wrong = {**ANSWERS, "X000001N": 0.99}  # the ncRNA of Aquifex, called coding
    home = fake_popcorn(tmp_path / "popcorn", answers=wrong)
    assert main(["--run", str(run), "--popcorn-home", str(home), "--jobs", "1",
                 "--external-dir", str(tmp_path / "unused")]) == 0
    table = scored(run)
    assert table.loc["Aquifex_aeolicus", "tp"] == 0 and table.loc["Aquifex_aeolicus", "fn"] == 1
    assert table.loc["Vibrio_cholerae", "f1"] == pytest.approx(1.0)


def test_the_record_keeps_which_species_crab_had_seen(tmp_path, run):
    home = fake_popcorn(tmp_path / "popcorn")
    main(["--run", str(run), "--popcorn-home", str(home),
          "--external-dir", str(tmp_path / "unused")])
    table = scored(run)
    assert bool(table.loc["Vibrio_cholerae", "crab_seen_in_training"]) is True
    assert bool(table.loc["Aquifex_aeolicus", "crab_seen_in_training"]) is False
    record = json.loads((run / "s31_popcorn_comparison" / "popcorn_comparison_meta.json").read_text())
    assert record["tool"]["genome"] is None, "a genome would give Popcorn what CRAB never sees"
    assert "housekeeping" in record["caveats"]["noncoding_class"]
    assert record["caveats"]["seen_in_training"].startswith("describes CRAB")


def test_a_sequence_popcorn_did_not_score_stops_the_step(tmp_path, run):
    """A silent gap would quietly drop sequences from one tool's column and not the others'."""
    home = fake_popcorn(tmp_path / "popcorn")
    popcorn = (home / "Popcorn.py").read_text().replace(
        'for name in names:', 'for name in names[:-1]:')
    (home / "Popcorn.py").write_text(popcorn, encoding="utf-8")
    with pytest.raises(SystemExit, match="Popcorn"):
        main(["--run", str(run), "--popcorn-home", str(home), "--jobs", "1",
                 "--external-dir", str(tmp_path / "unused")])




def test_a_relative_run_path_still_reaches_popcorn(tmp_path, run):
    """Popcorn is run from its own directory, so every path it is given must be absolute.

    Reproduces the failure of 2026-12-26 on the work PC: --run was given relative to backend/, as
    the README has it, and Popcorn could not open the output file because it resolved that path
    against its own folder instead.
    """
    home = fake_popcorn(tmp_path / "popcorn")
    relative = os.path.relpath(run, Path.cwd())
    assert not Path(relative).is_absolute()
    assert main(["--run", relative, "--popcorn-home", str(home),
                 "--external-dir", str(tmp_path / "unused")]) == 0
    assert (run / "s31_popcorn_comparison" / "popcorn_comparison.csv").is_file()


def test_the_stand_in_refuses_a_relative_path():
    """Guards the guard: the assertion above is what makes the previous test mean anything."""
    home = fake_popcorn(Path(tempfile.mkdtemp()))
    finished = subprocess.run([sys.executable, str(home / "Popcorn.py"), "-f", "parts/x.fa",
                               "-o", "parts/x.tsv"], capture_output=True, text=True)
    assert finished.returncode != 0
    assert "relative path" in finished.stderr



def test_the_cutoff_ceiling_is_written_and_is_never_worse(tmp_path, run):
    """The ceiling tunes the threshold on these very data, so it cannot fall below the own cutoff."""
    home = fake_popcorn(tmp_path / "popcorn")
    assert main(["--run", str(run), "--popcorn-home", str(home),
                 "--external-dir", str(tmp_path / "unused")]) == 0
    ceiling = pd.read_csv(run / "s31_popcorn_comparison" / "popcorn_threshold_ceiling.csv")
    assert list(ceiling["species"]) == sorted(ceiling["species"])
    assert (ceiling["f1_at_best_threshold"] >= ceiling["f1_own_cutoff"] - 1e-12).all()
    assert ceiling["best_threshold"].between(0, 1).all()


def test_the_v2_pickles_are_preferred_when_they_are_there():
    """Popcorn ships each pickle twice; the newer stack's copy is the one to load."""
    from app.training.modules.coding_tools import popcorn_model
    home = fake_popcorn(Path(tempfile.mkdtemp()))
    assert [p.name for p in popcorn_model(home)] == ["model.all.pickle", "genome.all.pickle"]
    for name in ("model.all.pickle", "genome.all.pickle"):
        (home / "DataFiles" / f"{name}.v2").write_text("newer", encoding="utf-8")
    assert [p.name for p in popcorn_model(home)] == ["model.all.pickle.v2", "genome.all.pickle.v2"]


def test_the_record_names_the_pickle_that_answered(tmp_path, run):
    home = fake_popcorn(tmp_path / "popcorn")
    (home / "DataFiles" / "model.all.pickle.v2").write_text("newer", encoding="utf-8")
    (home / "DataFiles" / "genome.all.pickle.v2").write_text("newer", encoding="utf-8")
    assert main(["--run", str(run), "--popcorn-home", str(home),
                 "--external-dir", str(tmp_path / "unused")]) == 0
    record = json.loads((run / "s31_popcorn_comparison" / "popcorn_comparison_meta.json").read_text())
    assert sorted(record["tool"]["model"]) == ["genome.all.pickle.v2", "model.all.pickle.v2"]


def test_the_fasta_is_taken_from_step_12_working_folder_too(tmp_path, run):
    """Step 12 writes it under tools/, which is where a run that kept it has it."""
    twelve = run / "s12_compare_tools_cpc2_cpat"
    (twelve / "tools").mkdir()
    for name in ("external_sequences.fasta", "external_sequences.csv"):
        (twelve / name).rename(twelve / "tools" / name)
    home = fake_popcorn(tmp_path / "popcorn")
    assert main(["--run", str(run), "--popcorn-home", str(home),
                 "--external-dir", str(tmp_path / "nothing")]) == 0
    record = json.loads((run / "s31_popcorn_comparison" / "popcorn_comparison_meta.json").read_text())
    assert record["sequences"]["source"].endswith("tools")


def test_a_missing_fasta_is_rebuilt_with_step_12_own_code(tmp_path, run):
    """A finished run does not keep step 12's working folder; the comparison must survive that."""
    twelve = run / "s12_compare_tools_cpc2_cpat"
    for name in ("external_sequences.fasta", "external_sequences.csv"):
        (twelve / name).unlink()
    external = tmp_path / "external"
    (external / "CDS").mkdir(parents=True)  # the layout s01 defines
    (external / "Aquifex_aeolicus_vf5.ASM862v1.ncrna.fa").write_text(
        ">a\nACGTACGTAC\n", encoding="utf-8")
    (external / "CDS" / "Aquifex_aeolicus_vf5.ASM862v1.cds.all.fa").write_text(
        ">b\nATGAAACCCGGGTAA\n", encoding="utf-8")
    home = fake_popcorn(tmp_path / "popcorn", answers={})  # every sequence gets 0.5
    assert main(["--run", str(run), "--popcorn-home", str(home),
                 "--external-dir", str(external)]) == 0
    record = json.loads((run / "s31_popcorn_comparison" / "popcorn_comparison_meta.json").read_text())
    assert record["sequences"]["source"].startswith("rebuilt")
    assert record["sequences"]["n"] == 2


def test_with_neither_a_fasta_nor_the_species_it_says_so(tmp_path, run):
    twelve = run / "s12_compare_tools_cpc2_cpat"
    for name in ("external_sequences.fasta", "external_sequences.csv"):
        (twelve / name).unlink()
    with pytest.raises(SystemExit, match="run step 12 first"):
        main(["--run", str(run), "--external-dir", str(tmp_path / "nowhere")])


def test_an_absent_popcorn_names_the_recipe(tmp_path, run):
    with pytest.raises(SystemExit, match="git clone"):
        main(["--run", str(run), "--popcorn-home", str(tmp_path / "nowhere"),
                 "--external-dir", str(tmp_path / "unused")])
