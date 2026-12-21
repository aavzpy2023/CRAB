import numpy as np
import pytest

from app.training.dataset import (
    FEATURE_COLUMNS, GROUP_COLUMN, LABEL_COLUMN, build_table, load_table, save_table,
    species_from_header, split_xy, train_test_indices, validate_table,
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
