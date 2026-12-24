"""Step 19: the figure compares three tools, so it must refuse scores of different sequences."""
import pandas as pd
import pytest

from app.training.s19_external_validation_figure import load_scores, main

SPECIES = (("Synechocystis_sp", 50, 3564, False), ("Bacillus_cereus", 189, 6001, True),
           ("Nitrosopumilus_maritimus", 39, 1795, False))


@pytest.fixture
def run(tmp_path):
    """A run with the tables of steps 7 and 12; every score is different, so a swap would show."""
    rows = [{"species": name, "n_ncRNA": nc, "n_coding": cds} for name, nc, cds, _ in SPECIES]
    crab = pd.DataFrame(rows).assign(f1=[0.91, 0.92, 0.93], mcc=[0.81, 0.82, 0.83],
                                     seen_in_training=[seen for *_, seen in SPECIES])
    tools = pd.concat([pd.DataFrame(rows).assign(tool=tool, f1=[at, at + 0.01, at + 0.02], mcc=at + 0.1)
                       for tool, at in (("CPAT", 0.5), ("CPC2", 0.2))])
    for folder, name, table in (("s07_validate_external", "external_validation.csv", crab),
                                # Another row order: the join must go by species, not by position.
                                ("s12_compare_tools_cpc2_cpat", "external_comparison.csv", tools.iloc[::-1])):
        (tmp_path / folder).mkdir()
        table.to_csv(tmp_path / folder / name, index=False)
    return tmp_path


def paths(run):
    return (run / "s07_validate_external" / "external_validation.csv",
            run / "s12_compare_tools_cpc2_cpat" / "external_comparison.csv")


def test_each_score_stays_with_its_species_and_tool(run):
    table = load_scores(*paths(run)).set_index("species")
    assert list(table.index) == sorted(name for name, *_ in SPECIES)
    row = table.loc["Bacillus_cereus"]
    assert (row["f1_CRAB"], row["f1_CPAT"], row["f1_CPC2"]) == pytest.approx((0.92, 0.51, 0.21))
    assert (row["mcc_CRAB"], row["mcc_CPAT"], row["mcc_CPC2"]) == pytest.approx((0.82, 0.6, 0.3))
    assert table["seen_in_training"].to_dict() == {name: seen for name, _, _, seen in SPECIES}


@pytest.mark.parametrize("change", ["fewer sequences", "missing species"])
def test_scores_of_other_sequences_are_refused(run, change):
    crab, tools = paths(run)
    table = pd.read_csv(tools)
    target = (table["tool"] == "CPC2") & (table["species"] == "Bacillus_cereus")
    if change == "fewer sequences":
        table.loc[target, "n_coding"] -= 1
    else:
        table = table[~target]
    table.to_csv(tools, index=False)
    with pytest.raises(SystemExit, match="CPC2.*Bacillus_cereus"):
        load_scores(crab, tools)


def test_a_table_that_does_not_know_the_training_species_is_refused(run):
    crab, tools = paths(run)
    pd.read_csv(crab).assign(seen_in_training=None).to_csv(crab, index=False)
    with pytest.raises(SystemExit, match="rerun step 7"):
        load_scores(crab, tools)


def test_the_figure_and_its_record_are_written_in_the_run(run):
    assert main(["--run", str(run)]) == 0
    assert {path.name for path in (run / "s19_external_validation_figure").iterdir()} == {
        "fig_external_validation.pdf", "fig_external_validation.png", "fig_external_validation.prov.json"}
