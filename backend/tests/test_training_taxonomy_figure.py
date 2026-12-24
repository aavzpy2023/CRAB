"""Step 16: the lineage of every species comes from its taxid, and the tree holds every species.

The genus in a name is not evidence of its phylum, which is the mistake the step exists to avoid, so
the fixtures use the real case. The rest pins the arithmetic and the geometry the figure rests on.
"""
import math

import pandas as pd
import pytest

from app.training.s16_taxonomy_figure import (RANKS, accession_number, layout, main, order_tips, phylum_counts,
                                              read_lineages, resolve_taxonomy, species_taxids, with_counts)

LINEAGES = {
    "10": ("Bacteroidota", "Flavobacteriia", "Flavobacteriales", "Flavobacteriaceae", "Flavobacterium"),
    "20": ("Bacillota", "Bacilli", "Caryophanales", "", ""),
    "30": ("Pseudomonadota", "Gammaproteobacteria", "Pseudomonadales", "Pseudomonadaceae", "Pseudomonas"),
}
ASSEMBLIES = (("flavobacterium_hydatis_gca_000000001", "10"),
              ("_flavobacterium_thermophilum_gca_000000002", "20"),
              ("flavobacterium_sp_1_gca_000000003", "10"), ("flavobacterium_sp_2_gca_000000004", "10"),
              ("_flavobacterium_sp_29_gca_000000005", "31"),
              ("pseudomonas_putida_gca_000000006", "30"))


@pytest.fixture
def sources(tmp_path):
    """A species table, a FASTA and a dump in the real formats; taxid 31 was merged into 30."""
    table = tmp_path / "species.txt"
    pd.DataFrame([{"species": label, "taxonomy_id": taxid, "assembly_accession": f"GCA_{label[-9:]}.1"}
                  for label, taxid in ASSEMBLIES]).to_csv(table, sep="\t", index=False)
    fasta = tmp_path / "ncRNA.fasta"  # Pseudomonas_putida is left out: only the species table has it
    fasta.write_text("".join(f">ENSB:x|{label}.ASM1v1.ncrna.fa\nACGT\n" for label, _ in ASSEMBLIES[:5]))
    (tmp_path / "merged.dmp").write_text("31\t|\t30\t|\n")
    (tmp_path / "rankedlineage.dmp").write_text("".join(
        "\t|\t".join((taxid, "name", "", *reversed(ranks), "Kingdom", "Bacteria")) + "\t|\n"
        for taxid, ranks in LINEAGES.items()))
    return tmp_path


@pytest.fixture
def counts():
    return pd.DataFrame({"group": ["Flavobacterium_hydatis", "Flavobacterium_sp", "Flavobacterium_thermophilum",
                                   "Pseudomonas_putida"],
                         "n_coding": [100, 200, 300, 400], "n_ncRNA": [1, 2, 3, 0]})


@pytest.fixture
def taxonomy(sources, counts):
    taxids = species_taxids(counts["group"], [sources / "ncRNA.fasta"], sources / "species.txt")
    lineages = read_lineages(sources, {t for found, _ in taxids.values() for t in found})
    return with_counts(resolve_taxonomy(taxids, lineages), counts)


def test_accession_number_ignores_the_version():
    assert accession_number("GCA_000093085.1") == accession_number("x_gca_000093085") == "000093085"
    assert accession_number("no_accession") is None


def test_phylum_follows_the_taxid_and_not_the_name(taxonomy):
    phylum = taxonomy.set_index("species")["phylum"]
    assert phylum["Flavobacterium_thermophilum"] == "Bacillota"
    assert phylum["Flavobacterium_hydatis"] == "Bacteroidota"


def test_a_group_over_two_phyla_takes_the_majority_and_says_so(taxonomy):
    row = taxonomy.set_index("species").loc["Flavobacterium_sp"]
    assert (row["phylum"], row["other_phyla"]) == ("Bacteroidota", "Pseudomonadota")


def test_a_species_missing_from_the_fasta_is_resolved_and_marked(taxonomy):
    row = taxonomy.set_index("species").loc["Pseudomonas_putida"]
    assert (row["phylum"], row["resolved_by"]) == ("Pseudomonadota", "species table")


def test_an_unknown_species_or_taxid_is_refused(sources):
    with pytest.raises(SystemExit, match="Nobody_knows"):
        species_taxids(["Nobody_knows"], [], sources / "species.txt")
    with pytest.raises(SystemExit, match="999"):
        read_lineages(sources, ["999"])


def test_phylum_counts_keep_every_species_and_sequence(taxonomy, counts):
    summary = phylum_counts(taxonomy)
    assert summary["n_species"].sum() == len(counts)
    assert summary["n_ncRNA"].sum() == counts["n_ncRNA"].sum()
    assert summary["n_coding"].sum() == counts["n_coding"].sum()


def test_every_species_is_one_evenly_spaced_tip(taxonomy):
    """An empty rank (the Bacillota here has no family or genus) must not lose its species."""
    tips = order_tips(taxonomy, list(phylum_counts(taxonomy)["phylum"]))
    ends = sorted(angle for angle, _, outer in layout(tips).spokes if outer == len(RANKS) + 1)
    assert ends == pytest.approx([i * 2 * math.pi / len(tips) for i in range(len(tips))])


def test_a_new_run_is_drawn_from_the_saved_lineages(tmp_path, taxonomy, counts):
    """What the end-to-end chain relies on: new counts, no dump, and a figure that follows them."""
    run = tmp_path / "run"
    run.mkdir()
    saved = tmp_path / "species_taxonomy.csv"
    taxonomy.drop(columns=["n_ncRNA", "n_coding"]).to_csv(saved, index=False)
    counts.assign(n_ncRNA=counts["n_ncRNA"] + 1).to_csv(run / "species_counts.csv", index=False)
    assert main(["--run", str(run), "--taxonomy", str(saved)]) == 0
    assert (run / "s16_taxonomy_figure" / "fig_taxonomy.pdf").exists()
    drawn = pd.read_csv(run / "s16_taxonomy_figure" / "phylum_counts.csv")
    assert drawn["n_ncRNA"].sum() == counts["n_ncRNA"].sum() + len(counts)


def test_a_species_without_a_saved_lineage_is_named(taxonomy, counts):
    lineages = taxonomy.drop(columns=["n_ncRNA", "n_coding"])
    with pytest.raises(SystemExit, match="Pseudomonas_putida"):
        with_counts(lineages[lineages["species"] != "Pseudomonas_putida"], counts)
