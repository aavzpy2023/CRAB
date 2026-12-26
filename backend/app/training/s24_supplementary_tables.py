"""Step 24: collect the manuscript's supplementary tables into one workbook.

The submission needs an ``.xlsx`` with one sheet per supplementary table. That file is **generated,
never maintained by hand** (user decision, 2026-12-25): a workbook edited by hand stops agreeing
with the run it came from on the first correction, and nothing then says which of the two the
manuscript quotes.

Every sheet is a table some other step already wrote. This step copies, it does not compute: it
reads the CSV, checks it against the run that produced it, and writes it out with a title, the path
it came from and the SHA-256 of that file, so any number in the workbook can be traced back to a
file in the run. ``TABLES`` below declares which table is which, so renumbering the supplementary
material is one edit here and nothing else.

What it refuses to write:

- a workbook for a launch whose ``full/`` phase never finished;
- a fold table whose rows do not match the folds that phase recorded (``cv``), since the table
  would then describe a cross-validation the model did not have;
- an external-validation table that does not carry one row per species with both classes counted.

Needs the ``paper`` extra (``openpyxl``), and steps 23 and 7 must have run on the launch.

Run it from ``backend/``::

    python -m app.training.s24_supplementary_tables                        # the published run
    python -m app.training.s24_supplementary_tables --run app/training/runs/<date>_<time>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import List, NamedTuple

import pandas as pd

try:
    from app.training.modules.steps import RUNS, banner, need_file, published_launch, require_backend_cwd, step_dir
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s24_supplementary_tables\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s24"
INSTALL_HINT = 'pip install -e ".[paper]"'

#: Name of the workbook, which is what the submission uploads.
WORKBOOK = "supplementary.xlsx"


class Table(NamedTuple):
    """One supplementary table: where it comes from and what it is called in the manuscript."""

    number: int
    sheet: str
    title: str
    phase: str
    source: str
    kind: str
    #: Whether the workbook may be built without it. Only a table that comes from a step outside
    #: s00_run_all's groups is optional, and it must be the last one, so leaving it out never
    #: renumbers another table.
    optional: bool = False


#: The supplementary tables, in the order the workbook holds them.
#:
#: ``number`` is what the manuscript cites. The order here is the order of the sheets, so changing
#: the numbering is changing this tuple: no other file names a supplementary table.
#:
#: The balanced-phase folds come first because the manuscript cites them first, in the algorithm
#: comparison, and the journal numbers supplementary items by order of first appearance.
TABLES = (
    Table(1, "S1 CV folds balanced", "Composition of the cross-validation folds of the balanced dataset, "
          "on which the three algorithms were compared",
          "balanced_fit", "s23_fold_composition/fold_composition.csv", "folds"),
    Table(2, "S2 CV folds full", "Composition of the cross-validation folds of the complete dataset",
          "full", "s23_fold_composition/fold_composition.csv", "folds"),
    Table(3, "S3 External by species", "Performance of CRAB on each species of the external validation set, "
          "at its natural class prevalence",
          "full", "s07_validate_external/external_validation.csv", "external"),
    Table(4, "S4 Popcorn cutoff ceiling", "How well Popcorn could classify each species of the external "
          "validation set if its cutoff were chosen on those same sequences, which bounds how much of "
          "its difference from CRAB is the cutoff rather than the ranking",
          "full", "s31_popcorn_comparison/popcorn_threshold_ceiling.csv", "ceiling", True),
)

#: Which step writes each kind of source, named in the error when the file is not there.
WRITTEN_BY = {
    "folds": "step 23 (python -m app.training.s23_fold_composition --run <launch>/<phase>)",
    "external": "step 7 (python -m app.training.s07_validate_external --run <launch>/full)",
    "ceiling": "step 31 (python -m app.training.s31_popcorn_comparison --run <launch>/full)",
}

#: Columns of the contents sheet.
CONTENTS = ("Table", "Title", "Sheet", "Rows", "Columns", "Source file", "SHA-256")

#: Shown with four decimals, which is what the manuscript quotes; the stored value keeps every digit.
DECIMALS = "0.0000"


def need_openpyxl() -> None:
    """Refuse early when the optional extra is not installed, naming what to install."""
    import importlib.util

    if not importlib.util.find_spec("openpyxl"):
        raise SystemExit(f"{STEP} needs: openpyxl\nInstall it with: {INSTALL_HINT}")


def digest(path: Path) -> str:
    """SHA-256 of a file, read in blocks."""
    digester = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digester.update(block)
    return digester.hexdigest()


def resolve_launch(given: Path | None) -> Path:
    """The launch folder to collect, refusing anything that is not one."""
    launch = given or RUNS / published_launch()
    if launch.name in ("full", "balanced_fit", "balanced_tune"):
        launch = launch.parent
    if not launch.name or not launch.is_dir():
        raise SystemExit(f"{STEP}: {launch} is not a launch folder; pass --run app/training/runs/<date>_<time>")
    if not (launch / "full" / "run_config.json").is_file():
        raise SystemExit(f"{STEP}: {launch}/full has no run_config.json, so that phase never finished. "
                         "The supplementary tables describe a finished run or they describe nothing.")
    return launch


def read_table(launch: Path, table: Table) -> pd.DataFrame:
    """One table's rows, from the step that wrote them."""
    path = launch / table.phase / table.source
    need_file(path, f"it is written by {WRITTEN_BY[table.kind]}")
    frame = pd.read_csv(path)
    if frame.empty:
        raise SystemExit(f"{STEP}: {path} holds no rows, so Supplementary Table {table.number} would be empty")
    return frame


def check_folds(launch: Path, table: Table, frame: pd.DataFrame) -> None:
    """Refuse a fold table that does not describe the folds that phase recorded."""
    config = json.loads((launch / table.phase / "run_config.json").read_text(encoding="utf-8"))
    folds = config.get("cv")
    if folds is not None and len(frame) != folds:
        raise SystemExit(f"{STEP}: {table.phase} was cross-validated in {folds} folds but its table holds "
                         f"{len(frame)} rows. Rerun {WRITTEN_BY['folds']}.")
    missing = [name for name in ("fold", "n_species", "n_ncRNA", "n_coding", "n_sequences") if name not in frame]
    if missing:
        raise SystemExit(f"{STEP}: the fold table of {table.phase} has no {', '.join(missing)}; "
                         f"it was written by an older step 23. Rerun {WRITTEN_BY['folds']}.")


def check_external(table: Table, frame: pd.DataFrame) -> None:
    """Refuse an external table that does not carry one measured row per species."""
    missing = [name for name in ("species", "n_ncRNA", "n_coding", "f1", "mcc", "seen_in_training")
               if name not in frame]
    if missing:
        raise SystemExit(f"{STEP}: the external validation table has no {', '.join(missing)}; "
                         f"it was written by an older step 7. Rerun {WRITTEN_BY['external']}.")
    repeated = sorted(frame["species"][frame["species"].duplicated()])
    if repeated:
        raise SystemExit(f"{STEP}: the external validation table names {repeated[0]} more than once, so "
                         f"Supplementary Table {table.number} would count a species twice")


def check_ceiling(table: Table, frame: pd.DataFrame) -> None:
    """Refuse a ceiling table whose tuned F1 is not a ceiling, which would mean it was mislabelled."""
    missing = [name for name in ("species", "f1_own_cutoff", "best_threshold", "f1_at_best_threshold")
               if name not in frame]
    if missing:
        raise SystemExit(f"{STEP}: the Popcorn ceiling table has no {', '.join(missing)}; "
                         f"it was written by an older step 31. Rerun {WRITTEN_BY['ceiling']}.")
    below = frame[frame["f1_at_best_threshold"] < frame["f1_own_cutoff"] - 1e-9]
    if not below.empty:
        raise SystemExit(f"{STEP}: {below['species'].iloc[0]} has a tuned F1 below Popcorn's own, so the "
                         f"column is not the ceiling Supplementary Table {table.number} says it is")


def check(launch: Path, table: Table, frame: pd.DataFrame) -> None:
    """Every check that applies to this kind of table."""
    if table.kind == "folds":
        check_folds(launch, table, frame)
    if table.kind == "external":
        check_external(table, frame)
    if table.kind == "ceiling":
        check_ceiling(table, frame)


def write_sheet(sheet, table: Table, frame: pd.DataFrame, source: str, sha: str) -> None:
    """One table on one worksheet: its caption, where it came from, then the rows themselves."""
    from openpyxl.styles import Alignment, Font
    from openpyxl.utils import get_column_letter

    sheet["A1"] = f"Supplementary Table {table.number}. {table.title}."
    sheet["A1"].font = Font(bold=True)
    sheet["A2"] = f"Source: {source} (SHA-256 {sha})"
    sheet["A2"].font = Font(italic=True, size=9)

    header_row = 4
    for column, name in enumerate(frame.columns, start=1):
        cell = sheet.cell(row=header_row, column=column, value=str(name))
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="left")
    for offset, row in enumerate(frame.itertuples(index=False), start=header_row + 1):
        for column, value in enumerate(row, start=1):
            cell = sheet.cell(row=offset, column=column)
            cell.value = value.item() if hasattr(value, "item") else value
            if isinstance(cell.value, float):
                cell.number_format = DECIMALS

    sheet.freeze_panes = sheet.cell(row=header_row + 1, column=1)
    for column, name in enumerate(frame.columns, start=1):
        widest = max([len(str(name))] + [len(f"{value:.4f}") if isinstance(value, float) else len(str(value))
                                         for value in frame[name].head(200)])
        sheet.column_dimensions[get_column_letter(column)].width = min(max(widest + 2, 10), 42)


def write_contents(sheet, launch: Path, rows: List[dict]) -> None:
    """The first sheet: what the workbook holds and which file each sheet came from."""
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    sheet["A1"] = "Supplementary Material"
    sheet["A1"].font = Font(bold=True, size=12)
    sheet["A2"] = (f"Generated by {STEP}_supplementary_tables from run {launch.name}. Every sheet is a table "
                   "written by a step of that run; nothing here is typed by hand.")
    sheet["A2"].font = Font(italic=True, size=9)

    for column, name in enumerate(CONTENTS, start=1):
        sheet.cell(row=4, column=column, value=name).font = Font(bold=True)
    for offset, row in enumerate(rows, start=5):
        for column, name in enumerate(CONTENTS, start=1):
            sheet.cell(row=offset, column=column, value=row[name])
    widths = (8, 70, 22, 8, 10, 52, 20)
    for column, width in enumerate(widths, start=1):
        sheet.column_dimensions[get_column_letter(column)].width = width


def build(launch: Path, out: Path) -> dict:
    """Write the workbook and return what went into it."""
    from openpyxl import Workbook

    book = Workbook()
    contents = book.active
    contents.title = "Contents"

    rows, sources, skipped = [], {}, []
    for table in TABLES:
        if table.optional and not (launch / table.phase / table.source).is_file():
            # Step 31 needs Popcorn, which is not a dependency of this project, so a machine without
            # it still builds the rest. The manuscript must not cite a table this leaves out.
            print(f"   Supplementary Table S{table.number} is left out: no {table.source}.\n"
                  f"   Run {WRITTEN_BY[table.kind]} on a machine with Popcorn to include it.")
            skipped.append(f"S{table.number}")
            continue
        frame = read_table(launch, table)
        check(launch, table, frame)
        path = launch / table.phase / table.source
        sha = digest(path)
        write_sheet(book.create_sheet(table.sheet), table, frame, path.as_posix(), sha)
        rows.append({"Table": f"S{table.number}", "Title": table.title, "Sheet": table.sheet,
                     "Rows": len(frame), "Columns": len(frame.columns),
                     "Source file": path.as_posix(), "SHA-256": sha[:16]})
        sources[f"S{table.number}"] = {"file": path.as_posix(), "bytes": path.stat().st_size,
                                       "sha256": sha, "rows": int(len(frame)),
                                       "columns": [str(name) for name in frame.columns]}

    write_contents(contents, launch, rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    book.save(out)
    return {"step": STEP, "run": launch.as_posix(), "workbook": out.as_posix(),
            "bytes": out.stat().st_size, "tables": sources, "left_out": skipped}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=None,
                        help="the launch folder to collect (default: the published run)")
    parser.add_argument("--out", type=Path, default=None,
                        help=f"where to write (default: <run>/s24_supplementary_tables/{WORKBOOK})")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, "the manuscript's supplementary tables, as one workbook")
    need_openpyxl()

    launch = resolve_launch(args.run)
    print(f"   run: {launch.name}")
    out = args.out or step_dir(launch, __file__) / WORKBOOK
    meta = build(launch, out)

    meta_path = out.parent / "supplementary_tables_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    for name, source in meta["tables"].items():
        print(f"   {name}: {source['rows']} rows from {source['file']}")
    print(f"\n{STEP}: {out}")
    print(f"{STEP}: {meta_path}")
    print(f"{STEP}: the numbering is the one declared in TABLES of {Path(__file__).name}; the manuscript "
          "must cite these tables in that order.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
