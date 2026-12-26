"""Step 24: the workbook must hold the run's own tables, or nothing at all."""
import json

import pandas as pd
import pytest

from app.training.s24_supplementary_tables import (
    TABLES, build, check_external, check_folds, read_table, resolve_launch)

FOLDS = 5
EXTERNAL = {"species": ["Aquifex_aeolicus", "Bacillus_cereus"], "assembly": ["a", "b"],
            "n_ncRNA": [51, 189], "n_coding": [1552, 6001], "f1": [0.99, 0.98], "mcc": [0.99, 0.98],
            "seen_in_training": [False, True]}


CEILING = {"species": ["Aquifex_aeolicus", "Bacillus_cereus"], "n_ncRNA": [51, 189],
           "n_coding": [1552, 6001], "f1_own_cutoff": [0.94, 0.8295],
           "best_threshold": [0.5, 0.42], "f1_at_best_threshold": [0.95, 0.84]}


def fold_frame(rows: int = FOLDS) -> pd.DataFrame:
    return pd.DataFrame([{"fold": i, "n_species": 137, "n_species_both_classes": 135, "n_ncRNA": 4824,
                          "n_coding": 680115, "n_sequences": 684939, "largest_species": 77589,
                          "f1_xgboost": 0.96} for i in range(rows)])


@pytest.fixture
def launch(tmp_path):
    """A launch folder holding exactly what the declared tables are read from."""
    folder = tmp_path / "20261225_0253"
    for phase in ("full", "balanced_fit"):
        (folder / phase).mkdir(parents=True)
        (folder / phase / "run_config.json").write_text(json.dumps({"cv": FOLDS}), encoding="utf-8")
        step = folder / phase / "s23_fold_composition"
        step.mkdir()
        fold_frame().to_csv(step / "fold_composition.csv", index=False)
    step = folder / "full" / "s07_validate_external"
    step.mkdir()
    pd.DataFrame(EXTERNAL).to_csv(step / "external_validation.csv", index=False)
    step = folder / "full" / "s31_popcorn_comparison"
    step.mkdir()
    pd.DataFrame(CEILING).to_csv(step / "popcorn_threshold_ceiling.csv", index=False)
    return folder


def sheets(path):
    import openpyxl

    return openpyxl.load_workbook(path)


def test_every_declared_table_becomes_a_sheet_of_its_own(launch, tmp_path):
    out = tmp_path / "supplementary.xlsx"
    meta = build(launch, out)
    book = sheets(out)
    assert book.sheetnames == ["Contents"] + [table.sheet for table in TABLES]
    assert [f"S{table.number}" for table in TABLES] == list(meta["tables"])


def test_a_sheet_carries_its_caption_the_file_and_that_file_s_digest(launch, tmp_path):
    out = tmp_path / "supplementary.xlsx"
    meta = build(launch, out)
    table = TABLES[0]
    sheet = sheets(out)[table.sheet]
    assert sheet["A1"].value == f"Supplementary Table {table.number}. {table.title}."
    assert meta["tables"]["S1"]["sha256"] in sheet["A2"].value
    assert (launch / table.phase / table.source).as_posix() in sheet["A2"].value


def test_the_rows_are_the_source_rows_and_stay_numbers(launch, tmp_path):
    out = tmp_path / "supplementary.xlsx"
    build(launch, out)
    sheet = sheets(out)[TABLES[0].sheet]
    assert sheet.max_row == 4 + FOLDS  # caption, source, blank, header, then the folds
    assert [cell.value for cell in sheet[4]][:2] == ["fold", "n_species"]
    assert sheet.cell(row=5, column=5).value == 680115
    assert isinstance(sheet.cell(row=5, column=8).value, float)


def test_folds_that_do_not_match_the_phase_are_refused(launch):
    table = TABLES[0]
    check_folds(launch, table, fold_frame())
    with pytest.raises(SystemExit, match="cross-validated in 5 folds"):
        check_folds(launch, table, fold_frame(rows=4))


def test_a_fold_table_from_an_older_step_names_the_column_it_lacks(launch):
    with pytest.raises(SystemExit, match="has no n_ncRNA"):
        check_folds(launch, TABLES[0], fold_frame().drop(columns=["n_ncRNA"]))


def test_a_species_counted_twice_is_refused():
    frame = pd.DataFrame(EXTERNAL)
    check_external(TABLES[2], frame)
    with pytest.raises(SystemExit, match="Bacillus_cereus more than once"):
        check_external(TABLES[2], pd.concat([frame, frame.tail(1)], ignore_index=True))


def test_an_external_table_from_an_older_step_names_the_column_it_lacks():
    with pytest.raises(SystemExit, match="has no mcc"):
        check_external(TABLES[2], pd.DataFrame(EXTERNAL).drop(columns=["mcc"]))


def test_a_missing_source_names_the_step_that_writes_it(launch):
    (launch / "full" / "s07_validate_external" / "external_validation.csv").unlink()
    with pytest.raises(SystemExit, match="s07_validate_external"):
        read_table(launch, TABLES[2])


def test_an_empty_source_is_refused(launch):
    table = TABLES[0]  # Its own phase, so renumbering the tables does not move this test's target.
    fold_frame().head(0).to_csv(launch / table.phase / table.source, index=False)
    with pytest.raises(SystemExit, match="holds no rows"):
        read_table(launch, table)


def test_a_phase_folder_resolves_to_the_launch_that_holds_it(launch):
    assert resolve_launch(launch / "full") == launch
    assert resolve_launch(launch) == launch


def test_a_launch_whose_full_phase_never_finished_is_refused(launch):
    (launch / "full" / "run_config.json").unlink()
    with pytest.raises(SystemExit, match="never finished"):
        resolve_launch(launch)


def test_the_contents_sheet_lists_one_row_per_table(launch, tmp_path):
    out = tmp_path / "supplementary.xlsx"
    build(launch, out)
    contents = sheets(out)["Contents"]
    assert contents.max_row == 4 + len(TABLES)
    assert [contents.cell(row=5 + i, column=1).value for i in range(len(TABLES))] == \
        [f"S{table.number}" for table in TABLES]


def test_an_optional_table_is_left_out_without_renumbering_the_others(launch, tmp_path, capsys):
    """Step 31 needs Popcorn, which is not a dependency, so the workbook must build without it."""
    (launch / "full" / "s31_popcorn_comparison" / "popcorn_threshold_ceiling.csv").unlink()
    meta = build(launch, tmp_path / "supplementary.xlsx")
    optional = [f"S{table.number}" for table in TABLES if table.optional]
    assert meta["left_out"] == optional
    assert list(meta["tables"]) == [f"S{table.number}" for table in TABLES if not table.optional]
    assert "Popcorn" in capsys.readouterr().out
    assert sheets(tmp_path / "supplementary.xlsx").sheetnames == \
        ["Contents"] + [table.sheet for table in TABLES if not table.optional]


def test_a_ceiling_below_the_own_cutoff_is_refused(launch, tmp_path):
    """Mislabelled: a threshold tuned on the data cannot do worse than the fixed one."""
    broken = dict(CEILING) | {"f1_at_best_threshold": [0.1, 0.84]}
    pd.DataFrame(broken).to_csv(
        launch / "full" / "s31_popcorn_comparison" / "popcorn_threshold_ceiling.csv", index=False)
    with pytest.raises(SystemExit, match="not the ceiling"):
        build(launch, tmp_path / "supplementary.xlsx")
