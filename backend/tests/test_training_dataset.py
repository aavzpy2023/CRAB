import numpy as np
import pytest

from app.training.modules.dataset import (
    FEATURE_COLUMNS, GROUP_COLUMN, LABEL_COLUMN, build_table, load_table, save_table,
    binomial, species_from_header, split_xy, train_test_indices, validate_table,
)
from app.utils.feature_extraction import KMER_KEYS, extract_3mers
from tests.training_helpers import synthetic_fasta, synthetic_table


def test_feature_columns_are_the_64_codons_in_inference_order():
    assert FEATURE_COLUMNS == KMER_KEYS
    assert len(FEATURE_COLUMNS) == 64


def test_species_from_ensembl_header():
    header = "ENSB:sLB8W5oNbjal3Qx|Acinetobacter_baumannii_gca_900495945.24276_2_285.ncrna.fa_strain1.fa"
    assert species_from_header(header) == "Acinetobacter_baumannii"
    assert species_from_header("plain_header") is None


def test_grouping_is_the_species_not_the_assembly():
    """Strains of one species must land in a single group, or the split leaks near-identical genomes."""
    strains = ["Escherichia_coli_str_k_12_substr_mg1655", "Escherichia_coli_o157_h7_str_sakai",
               "Escherichia_coli"]
    assert {binomial(s) for s in strains} == {"Escherichia_coli"}
    # A reclassified genus arrives bracketed and lowercased; it joins the plain name's group.
    assert binomial("_bacillus_thuringiensis_serovar_konkukian") == binomial("Bacillus_thuringiensis_hd_771")
    # Unidentified isolates of a genus are pooled: they cannot be shown to be different species.
    assert binomial("Pseudomonas_sp_v5_8f") == binomial("Pseudomonas_sp_yf23") == "Pseudomonas_sp"
    # Candidatus is a status prefix, so the genus is the second token.
    assert binomial("Candidatus_Nitrosocosmicus_sp_abc") == "Candidatus_Nitrosocosmicus_sp"
    assert binomial("Mycobacteroides") == "Mycobacteroides"
    assert binomial("") is None


def test_build_table_matches_inference_features_and_labels():
    fasta = {
        "coding_protein": b">ENSB:a|Sp1_gca_1\nATGAAATAA\n",
        "ncRNA": b">ENSB:b|Sp2_gca_1\nGUGAUU\n>ENSB:c|Sp2_gca_1\nAC\n",
    }
    # validate_table needs >= 10 per class, so repeat the records
    table = build_table({k: v * 10 for k, v in fasta.items()})
    coding = table[table[LABEL_COLUMN] == 0].iloc[0]
    rna = table[table[LABEL_COLUMN] == 1].iloc[0]
    assert coding[FEATURE_COLUMNS].tolist() == pytest.approx(extract_3mers("ATGAAATAA"))
    assert rna[FEATURE_COLUMNS].tolist() == pytest.approx(extract_3mers("GTGATT"))  # U -> T
    assert coding[GROUP_COLUMN] == "Sp1"
    assert (table[LABEL_COLUMN] == 1).sum() == 10  # the 2-nt sequences were dropped


def test_build_table_rejects_unknown_class():
    with pytest.raises(ValueError, match="Unknown classes"):
        build_table({"mRNA": b">a\nACGT\n"})


def test_build_table_without_group_function_has_no_group_column():
    fasta = {"coding_protein": synthetic_fasta(12, 0), "ncRNA": synthetic_fasta(12, 1)}
    assert GROUP_COLUMN not in build_table(fasta, group_fn=None).columns


@pytest.mark.parametrize("mutate, message", [
    (lambda t: t.drop(columns=["AAA"]), "Missing columns"),
    (lambda t: t.assign(AAA=np.nan), "missing values"),
    (lambda t: t.assign(AAA=-0.1), r"\[0, 1\]"),
    (lambda t: t.assign(AAA=0.9), "sum to more than 1"),
    (lambda t: t.assign(label=2), "Labels must be"),
    (lambda t: t[t[LABEL_COLUMN] == 0], "fewer than"),
])
def test_validate_table_rejects_bad_tables(mutate, message):
    with pytest.raises(ValueError, match=message):
        validate_table(mutate(synthetic_table()))


def test_validate_table_accepts_synthetic_table():
    validate_table(synthetic_table())


def test_save_and_load_table_round_trip(tmp_path):
    table = synthetic_table()
    save_table(table, tmp_path / "t.csv")
    X, y, groups = load_table(tmp_path / "t.csv")
    assert X.shape == (len(table), 64)
    assert list(X.columns) == FEATURE_COLUMNS
    assert y.tolist() == table[LABEL_COLUMN].tolist()
    assert groups.tolist() == table[GROUP_COLUMN].tolist()
    np.testing.assert_allclose(X.values, table[FEATURE_COLUMNS].values)


def test_split_xy_without_group_column_returns_no_groups():
    _, _, groups = split_xy(synthetic_table().drop(columns=[GROUP_COLUMN]))
    assert groups is None


def test_train_test_indices_partition_and_stratify():
    y = np.array([0] * 80 + [1] * 40)
    train, test = train_test_indices(y, test_size=0.25, seed=1)
    assert set(train).isdisjoint(test)
    assert sorted(np.concatenate([train, test])) == list(range(len(y)))
    assert y[test].mean() == pytest.approx(y.mean(), abs=0.05)


def test_train_test_indices_are_deterministic_per_seed():
    y = np.array([0, 1] * 50)
    a = train_test_indices(y, seed=3)
    b = train_test_indices(y, seed=3)
    c = train_test_indices(y, seed=4)
    assert (a[1] == b[1]).all()
    assert not np.array_equal(a[1], c[1])


def test_group_split_never_shares_a_group():
    table = synthetic_table(n_per_class=60, n_groups=12)
    _, y, groups = split_xy(table)
    train, test = train_test_indices(y, groups, test_size=0.2, seed=0)
    assert set(groups[train]).isdisjoint(groups[test])
    assert len(test) > 0


def _many(prefix, seq, n=12):
    return b"".join(b">%s%d|Esch_gca_1\n%s\n" % (prefix, i, seq) for i in range(n))


def test_build_table_skips_rejects_instead_of_dying_and_counts_them():
    """A reference FASTA of millions of records must not die on one bad sequence."""
    coding = _many(b"c", b"ACGTACGTACGT") + b">bad|Esch_gca_1\nACGTRYKMACGT\n>tiny|Esch_gca_1\nAC\n"
    table = build_table({"coding_protein": coding, "ncRNA": _many(b"n", b"TTTAAATTTAAA")})

    assert len(table) == 24  # the reject and the short one are gone, the rest survive
    stats = table.attrs["parse_stats"]["coding_protein"]
    assert stats["kept"] == 12
    assert stats["skipped_invalid"] == 1
    assert stats["skipped_short"] == 1
    assert set(stats["offending_chars"]) == {"R", "Y", "K", "M"}
    assert table.attrs["parse_stats"]["ncRNA"]["skipped_invalid"] == 0


def test_the_api_parser_stays_strict_on_a_users_upload():
    """Tolerance is for bulk reference data only; a bad upload must still be refused."""
    import pytest
    from pydantic import ValidationError

    from app.utils.fasta_parser import parse_fasta_bytes

    with pytest.raises(ValidationError):
        parse_fasta_bytes(b">bad|x\nACGTRYKM\n")


def test_parse_stats_reach_the_saved_table_metadata(tmp_path):
    import json

    from app.training.modules.dataset import prepare_table

    fasta = {"coding_protein": _many(b"c", b"ACGTACGTACGT") + b">bad|Esch_gca_1\nACGTRYKMACGT\n",
             "ncRNA": _many(b"n", b"TTTAAATTTAAA")}
    out = tmp_path / "t.csv"
    prepare_table(out, fasta)
    meta = json.loads((tmp_path / "t.csv.meta.json").read_text())
    assert meta["parse_stats"]["coding_protein"]["skipped_invalid"] == 1
    # a rebuild must still be recognised as cached despite the extra key
    _, status = prepare_table(out, fasta)
    assert status == "loaded"


def test_external_audit_separates_a_species_from_a_lookalike(tmp_path):
    """The External Validation audit must tell a species' own sequence from another species' identical one.

    Both are byte-identical matches; only the first is leakage of the kind the split prevents. The
    second really happens: a training assembly can carry another organism's genes (BEST7613 holds
    the Synechocystis genome), so it is counted and named, not silently merged with the first.
    """
    from app.training.s01_audit_external_set import audit, index_training

    own, shared, unique = "ATGAAACCCTTT", "ATGGGGCCCAAA", "ATGTTTTTTCCC"
    train_nc = tmp_path / "ncRNA.fasta"
    train_nc.write_text(
        f">ENSB:aaa|Genus_alpha_str_1_gca_000001.ASM1v1.ncrna.fa\n{own}\n"
        f">ENSB:bbb|Genus_beta_str_9_gca_000009.ASM9v1.ncrna.fa\n{shared}\n")
    train_cds = tmp_path / "cRNA.fasta"
    train_cds.write_text(f">ENSB:ccc|Genus_beta_str_9_gca_000009.ASM9v1.cds.all.fa\n{unique}\n")

    external = tmp_path / "ext"
    (external / "CDS").mkdir(parents=True)
    (external / "Genus_alpha_str_1_gca_000001.ASM1v1.ncrna.fa_strain1.fa").write_text(
        f">one\n{own}\n>two\n{shared}\n>three\nACGTACGTACGT\n")
    (external / "CDS" / "Genus_gamma_str_3_gca_000003.ASM3v1.cds.all.fa").write_text(f">four\n{unique}\n")

    origin, species, sources = index_training(train_nc, train_cds)
    table = audit(external, origin, species, sources).set_index("species")

    alpha = table.loc["Genus_alpha"]
    assert alpha.same_species_copies == 1 and alpha.other_species_copies == 1
    assert alpha.donors == "Genus_beta" and bool(alpha.species_in_training)
    gamma = table.loc["Genus_gamma"]
    assert gamma.same_species_copies == 0 and gamma.other_species_copies == 1
    assert not gamma.species_in_training and not gamma.assembly_in_training
