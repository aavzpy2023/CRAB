"""Step 12: CPAT and CPC2 must be scored on the same sequences, and through the same metric code,
as CRAB in step 7. Anything that lets one tool see a different set, or lose a sequence quietly,
turns the paper's comparison into a comparison of inputs.

CPAT and CPC2 are external programs and are not installed for the suite; what is tested here is
everything around them — which sequences are written, how their output is read, how a tool that
drops sequences is caught, and that the metrics come from the shared function.
"""
import numpy as np
import pandas as pd
import pytest

from app.training.modules.coding_tools import (check_covered, equal_sensitivity_cutoff,
                                               generated_id, parse_cpat)
from app.training.modules.dataset import binomial
from app.training.s12_compare_tools_cpc2_cpat import (external_sequences, metrics_per_species,
                                                      training_fasta)

CODING = "ATG" + "GCA" * 30 + "TAA"
NCRNA = "GGCATCATCATCATC" * 4


def external_set(root, species=("Aquifex_aeolicus_vf5_gca_000008625", "Bacillus_cereus_gca_001901305"),
                 n_ncrna=3, n_coding=4, bad=False):
    """A folder shaped like ncRNA_top1/: one ncRNA FASTA per species, its CDS under CDS/."""
    (root / "CDS").mkdir(parents=True, exist_ok=True)
    for name in species:
        ncrna = [NCRNA] * n_ncrna
        if bad:
            ncrna.append("ACGTWKRY" * 4)  # IUPAC codes: step 7 drops these, so step 12 must too
        (root / f"{name}.ASM1v1.ncrna.fa_strain1.fa").write_text(
            "".join(f">{name}_nc{i} ncrna chromosome:x\n{s}\n" for i, s in enumerate(ncrna)))
        (root / "CDS" / f"{name}.ASM1v1.cds.all.fa").write_text(
            "".join(f">{name}_cds{i} cds chromosome:x\n{CODING}\n" for i in range(n_coding)))
    return root


def test_one_fasta_holds_every_sequence_and_the_map_says_what_each_one_is(tmp_path):
    """The file is the evidence that the three tools read the same set, so it carries all of it."""
    fasta, table = external_sequences(external_set(tmp_path / "ext"), tmp_path / "work")

    assert fasta.read_text().count(">") == len(table) == 2 * (3 + 4)
    assert set(table["true_class"]) == {"ncRNA", "coding_protein"}
    assert table["species"].nunique() == 2
    assert set(table["species"]) == {binomial("Aquifex_aeolicus_vf5_gca_000008625"),
                                     binomial("Bacillus_cereus_gca_001901305")}
    assert table["id"].is_unique
    assert (table["original_id"] != "").all()  # the map goes back to the Ensembl identifier


def test_the_sequences_step_7_drops_are_not_handed_to_the_other_tools(tmp_path):
    """Step 7 refuses an IUPAC ambiguity code; a tool reading the raw FASTA would score it anyway."""
    fasta, table = external_sequences(external_set(tmp_path / "ext", bad=True), tmp_path / "work")

    assert len(table) == 2 * (3 + 4)  # the fourth ncRNA of each species is gone
    assert "W" not in fasta.read_text().upper().replace(">X", "")


def test_the_generated_identifier_survives_a_tool_that_upper_cases_it():
    """CPAT upper-cases identifiers and cuts them at the first space; ours must not collide."""
    names = [generated_id(i, i % 2 == 0) for i in range(1, 500)]
    assert len(set(names)) == len(names)
    assert len({n.upper() for n in names}) == len(names)
    assert all(n == n.upper() and " " not in n for n in names)
    assert generated_id(1, True) != generated_id(1, False)  # class is part of it


def test_a_tool_that_scored_fewer_sequences_is_refused(tmp_path):
    """A silent gap would make one column of the paper's table a different experiment."""
    _, table = external_sequences(external_set(tmp_path / "ext"), tmp_path / "work")

    check_covered(table["id"], table, "CPAT")  # complete: no complaint
    with pytest.raises(SystemExit, match="did not read the same set"):
        check_covered(table["id"][:-2], table, "CPAT")


def test_cpat_sequences_without_an_orf_are_scored_as_noncoding_not_dropped(tmp_path):
    """CPAT writes them to a file of their own; leaving them out would shrink only its sample."""
    prefix = tmp_path / "cpat"
    pd.DataFrame({"seq_ID": ["X000001N", "X000002C"], "Coding_prob": [0.1, 0.9]}).to_csv(
        f"{prefix}.ORF_prob.best.tsv", sep="\t", index=False)
    (tmp_path / "cpat.no_ORF.txt").write_text("X000003N\nX000004N\n\n")

    scores = parse_cpat(prefix)

    assert sorted(scores.index) == ["X000001N", "X000002C", "X000003N", "X000004N"]
    assert scores["X000003N"] == 0.0  # no reading frame is CPAT's own evidence of non-coding
    assert scores["X000002C"] == 0.9


def test_the_cpat_cutoff_is_where_sensitivity_meets_specificity():
    """Its authors' rule, not a maximum of some metric, so it is reproduced and not invented."""
    y = np.array([1] * 50 + [0] * 50)                      # 1 = ncRNA
    coding_prob = np.concatenate([np.linspace(0.0, 0.6, 50), np.linspace(0.4, 1.0, 50)])

    cutoff = equal_sensitivity_cutoff(y, coding_prob)

    sensitivity = (coding_prob[y == 0] > cutoff).mean()
    specificity = (coding_prob[y == 1] <= cutoff).mean()
    assert abs(sensitivity - specificity) < 0.05
    assert 0.3 < cutoff < 0.7


def test_a_species_with_one_class_only_still_yields_a_row():
    """Four external species have no coding download; the comparison must not lose them."""
    table = pd.DataFrame({"id": ["X000001N", "X000002N"], "species": ["Aquifex_aeolicus"] * 2,
                          "true_class": ["ncRNA", "ncRNA"]})
    rows = metrics_per_species(table, pd.Series([0.9, 0.8], index=table["id"]),
                               pd.Series([1, 1], index=table["id"]), "CPC2")

    assert len(rows) == 1 and rows[0]["n_coding"] == 0
    assert rows[0]["tp"] == 2 and rows[0]["fp"] == 0
    assert np.isnan(rows[0]["auc"])  # one class cannot be ranked against another


def test_cpat_is_retrained_on_the_collections_with_the_exclusions_applied(tmp_path):
    """The co-author's CPAT model predates the exclusion, and that assembly is in the external set."""
    ncrna = tmp_path / "ncrna.fa"
    coding = tmp_path / "coding.fa"
    ncrna.write_text(f">ENSB:a|Bacillus_subtilis_best7613_gca_000328745.ASM1v1.ncrna.fa\n{NCRNA}\n"
                     f">ENSB:b|Aquifex_aeolicus_vf5_gca_000008625.ASM1v1.ncrna.fa\n{NCRNA}\n")
    coding.write_text(f">ENSB:c|Geovibrio_thiophilus_gca_004087915.ASM1v1.cds.all.fa\n{CODING}\n")

    coding_fa, noncoding_fa, records = training_fasta(
        ncrna, coding, ["Bacillus_subtilis_best7613"], tmp_path / "work")

    assert noncoding_fa.read_text().count(">") == 1  # BEST7613 is gone
    assert coding_fa.read_text().count(">") == 1
    assert set(records["kind"]) == {"coding", "noncoding"}
    assert "Bacillus_subtilis" not in set(records["species"])
    assert records["id"].is_unique


def test_the_cutoff_comes_from_folds_no_model_of_which_saw_the_species(tmp_path, monkeypatch):
    """CPAT's cutoff decides its F1, so it must rest on sequences the fitted model has not seen.

    Grouping by species is the point: a cutoff read off a held-out fold that still shares a species
    with the training half would be read off sequences the model has effectively already seen.
    """
    import app.training.modules.coding_tools as s12

    species = [f"Species_{n}" for n in range(6)]
    rows, sequences = [], {}
    for index, name in enumerate(species):
        for kind in ("coding", "noncoding"):
            for repeat in range(4):
                identifier = generated_id(len(rows) + 1, kind == "noncoding")
                rows.append({"id": identifier, "kind": kind, "species": name})
                sequences[identifier] = CODING if kind == "coding" else NCRNA
    records = pd.DataFrame(rows)
    work = tmp_path / "work"
    work.mkdir()
    paths = {}
    for kind in ("coding", "noncoding"):
        paths[kind] = work / f"cpat_train_{kind}.fa"
        block = records[records["kind"] == kind]["id"]
        paths[kind].write_text("".join(f">{i}\n{sequences[i]}\n" for i in block))

    of_species = dict(zip(records["id"], records["species"]))
    seen = []

    def fake_build(coding, noncoding, prefix, cpat_home):
        trained = {of_species[line[1:]]
                   for path in (coding, noncoding)
                   for line in path.read_text().splitlines() if line.startswith(">")}
        seen.append({"trained": trained})
        return prefix.with_suffix(".hexamer.tsv"), prefix.with_suffix(".logit.RData")

    def fake_scores(fasta, hexamer, logit, prefix, cpat_home):
        held = [line[1:] for line in fasta.read_text().splitlines() if line.startswith(">")]
        seen[-1]["held"] = {of_species[i] for i in held}
        # Coding sequences score high, ncRNA low, so the crossing point is well defined.
        return pd.Series([0.9 if i.endswith("C") else 0.1 for i in held], index=held)

    monkeypatch.setattr(s12, "build_cpat_model", fake_build)
    monkeypatch.setattr(s12, "cpat_scores", fake_scores)

    cutoff, how = s12.cross_validated_cutoff(records, paths["coding"], paths["noncoding"],
                                             work, tmp_path / "bin", folds=3, seed=7)

    assert len(seen) == 3
    for fold in seen:
        assert not (fold["trained"] & fold["held"]), "a species was on both sides of a fold"
    out_of_fold = pd.read_csv(work / "cpat_out_of_fold.csv")
    assert len(out_of_fold) == len(records)  # every sequence scored exactly once, by one fold
    assert out_of_fold["coding_prob"].notna().all()
    assert set(out_of_fold["fold"]) == {1, 2, 3}
    assert 0.1 <= cutoff <= 0.9
    assert how == {"folds": 3, "seed": 7, "grouped_by": "species",
                   "out_of_fold": str(work / "cpat_out_of_fold.csv")}
    assert not list(work.glob("cpat_fold*")), "the per-fold sequence files were left behind"

    # Audit r3 R5: work/ is gitignored scratch, so the step keeps the one table that is evidence.
    kept = tmp_path / "step"
    _, how_kept = s12.cross_validated_cutoff(records, paths["coding"], paths["noncoding"],
                                             work, tmp_path / "bin", folds=3, seed=7, keep=kept)
    assert how_kept["out_of_fold"] == str(kept / "cpat_out_of_fold.csv")
    assert (kept / "cpat_out_of_fold.csv").is_file()


def test_cpat_without_r_is_caught_where_it_happens_and_not_minutes_later(tmp_path, monkeypatch):
    """CPAT reports success with no R and writes no model; the step must not believe it.

    Measured on a machine with R absent from PATH: ``make_logitModel`` prints "The logistic
    regression model is saved as <prefix>.logit.RData", creates nothing and exits 0. Trusting the
    exit code means the run carries on, spends ten folds of cross-validation and only then fails
    inside ``cpat``, on a missing ORF table that names neither the cause nor the cure.
    """
    import app.training.modules.coding_tools as ct

    coding, noncoding = tmp_path / "c.fa", tmp_path / "n.fa"
    coding.write_text(f">C1\n{CODING}\n")
    noncoding.write_text(f">N1\n{NCRNA}\n")
    monkeypatch.setattr(ct, "tool_binary", lambda name, home, hint: tmp_path / name)
    monkeypatch.setattr(ct.subprocess, "run",
                        lambda *a, **k: type("R", (), {"returncode": 0, "stderr": ""})())
    monkeypatch.setattr(ct, "run", lambda command, cwd=None, env=None: None)  # exits 0, writes nothing

    with pytest.raises(SystemExit, match="exited 0 but wrote no model"):
        ct.build_cpat_model(coding, noncoding, tmp_path / "bacterial", tmp_path / "bin")


def test_cpat_is_given_its_own_folder_on_path_so_it_can_find_rscript(tmp_path):
    """An R installed beside CPAT is invisible to it unless that folder is on PATH."""
    import app.training.modules.coding_tools as ct

    env = ct.cpat_environment(tmp_path / "envs" / "crabtools" / "bin")

    assert env["PATH"].split(":")[0] == str(tmp_path / "envs" / "crabtools" / "bin")
    assert len(env["PATH"].split(":")) > 1  # the inherited PATH is kept behind it


def test_cpc2_is_given_absolute_paths_because_it_runs_from_its_own_folder(tmp_path, monkeypatch):
    """CPC2 is launched with its own directory as the working directory, so it resolves a relative
    path against that and stops with "is not a file" -- which is how steps 12 and 13 of the
    2026-12-24 end-to-end run died, both having been given a relative --run."""
    from pathlib import Path

    import app.training.modules.coding_tools as ct

    home = tmp_path / "CPC2_standalone-1.0.1"
    (home / "bin").mkdir(parents=True)
    (home / "bin" / "CPC2.py").write_text("")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "seqs.fasta").write_text(">a\nACGT\n")
    (tmp_path / "run" / "out.txt").write_text("id\tcoding_probability\tlabel\na\t0.9\tcoding\n")

    seen = {}
    monkeypatch.setattr(ct, "run", lambda command, cwd=None, env=None: seen.update(command=command))

    ct.cpc2_scores(Path("run/seqs.fasta"), Path("run/out"), home, "python")

    given = {arg for arg in seen["command"] if "run/" in arg}
    assert given, seen["command"]
    for arg in given:
        assert Path(arg).is_absolute(), f"CPC2 cannot resolve {arg} from {home}"


def program(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(mode=0o755)
    return path


def test_the_tools_are_found_where_the_readme_and_our_machines_put_them(tmp_path, monkeypatch):
    """A reviewer follows the recipe and runs the chain; there is no path left to remember."""
    import app.training.modules.coding_tools as ct

    env, documented, older = tmp_path / "env/bin", tmp_path / "crab-tools", tmp_path / "share"
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(ct.sys, "executable", str(env / "python"))
    assert ct.find_cpat((documented, older)) == env  # nowhere: the message then names this environment
    assert ct.find_cpc2((documented, older)) == documented / "CPC2_standalone-1.0.1"

    program(older / "cpat-venv/bin/cpat")
    program(older / "cpc2-src/CPC2_standalone-1.0.1/bin/CPC2.py")
    assert ct.find_cpat((documented, older)) == older / "cpat-venv/bin"
    assert ct.find_cpc2((documented, older)) == older / "cpc2-src/CPC2_standalone-1.0.1"

    program(env / "cpat")
    program(documented / "CPC2_standalone-1.0.1/bin/CPC2.py")
    assert ct.find_cpat((documented, older)) == env
    assert ct.find_cpc2((documented, older)) == documented / "CPC2_standalone-1.0.1"


def test_only_what_is_absent_is_reported_missing(tmp_path, monkeypatch):
    import app.training.modules.coding_tools as ct

    cpat, cpc2, state = tmp_path / "cpat", tmp_path / "cpc2", {"returncode": 0}
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(ct.subprocess, "run", lambda *a, **k: type("R", (), dict(state))())

    def missing():
        return " | ".join(ct.missing_tools(cpat, cpc2, "python"))

    for name in ("cpat", "make_hexamer_tab", "make_logitModel"):
        program(cpat / name)
    assert missing().startswith("Rscript") and "curl -L" in missing()  # it says how to get CPC2
    program(cpat / "Rscript")
    program(cpc2 / "bin/CPC2.py")
    assert "not compiled" in missing() and "Rscript" not in missing()
    for name in ("svm-scale", "svm-predict"):
        program(cpc2 / "libs/libsvm/libsvm-3.18" / name)
    assert missing() == ""
    state["returncode"] = 1
    assert "biopython" in missing()
