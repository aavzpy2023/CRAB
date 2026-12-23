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

from app.training.modules.dataset import binomial
from app.training.s12_compare_tools import (_check_covered, equal_sensitivity_cutoff,
                                            external_sequences, generated_id, metrics_per_species,
                                            parse_cpat, training_fasta)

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

    _check_covered(table["id"], table, "CPAT")  # complete: no complaint
    with pytest.raises(SystemExit, match="did not read the same set"):
        _check_covered(table["id"][:-2], table, "CPAT")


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
