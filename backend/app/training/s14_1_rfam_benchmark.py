"""Step 14.1 — what the Rfam validation set is made of, counted per RNA class.

The Rfam validation section quotes counts the manuscript never breaks down: it gives the four
category sizes before redundancy reduction and a single total after it, then makes three claims that
need the per-category sizes *after* reduction ("cis-regulatory accounted for the largest number of
misclassified sequences", "antisense RNAs showed the highest relative error rate", "no CRISPR
sequences were misclassified") and a figure that needs them too. This step produces those
denominators, and every number the section quotes about the set itself, as a CSV.

It counts; it does not build. The set was built by the co-author between 13 and 18 December 2026 and
its artefacts are in ``datasets/rfam/``: a table of Rfam sequence regions carrying each region's
family, class and coordinates, the FASTA that survived CD-HIT-EST at 80 % identity and 80 % coverage,
and the identifiers that BLASTN placed at 90 % identity and 80 % query coverage of a training
sequence. The region table is what makes the set traceable: no script of hers produced it, the family
selection having been done by hand, so the table is the only record of which families and categories
went in. That is why this step refuses to report anything if a sequence in the FASTA is absent from
it — a count whose provenance is broken is worse than no count.

What the step therefore guarantees:

* **Every sequence counted has its category from the table**, matched by the ``esl-sfetch``
  coordinate string that is both its FASTA identifier and the table's key.
* **The reduction chain adds up**: regions in the table, sequences after CD-HIT-EST, sequences
  excluded for similarity to training, sequences retained. Each stage is reported per category and in
  total, so the section can state any of them without a hand calculation.
* **The discrepancy is reported, not hidden.** The table holds 260,792 regions and the manuscript
  says 258,222 sequences entered CD-HIT-EST. The 2,570 missing are not recoverable from here, so the
  meta JSON states both numbers and leaves the difference named.

Usage:
    python -m app.training.s14_1_rfam_benchmark
    python -m app.training.s14_1_rfam_benchmark --regions PATH --fasta PATH --out DIR
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Set

import pandas as pd

try:
    from app.training.modules.steps import banner, need_file, step_dir
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s14_1_rfam_benchmark\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s14_1"

HERE = Path(__file__).resolve().parent
RFAM_DIR = HERE / "datasets" / "rfam"
BENCHMARK_DIR = RFAM_DIR / "benchmark"

REGIONS = BENCHMARK_DIR / "regiones_bacteria_benchmark.tsv"
FASTA = BENCHMARK_DIR / "Rfam_bacteria1_80.fa"
EXCLUDED = BENCHMARK_DIR / "secuencias_excluidas90.txt"
RETAINED = BENCHMARK_DIR / "Rfam_sin_similitud90.fa"

OUT_DIR = HERE / "runs" / "rfam"

# The co-author's reported size of the set that entered CD-HIT-EST. The region table holds more; the
# difference is stated in the output rather than silently resolved.
REPORTED_BEFORE_CDHIT = 258_222

CDHIT_IDENTITY = 0.80
CDHIT_COVERAGE = 0.80
BLAST_IDENTITY = 90.0
BLAST_COVERAGE = 80.0
RFAM_RELEASE = "15.1"


def digest(path: Path) -> str:
    """SHA-256 of a file, read in blocks because the region table is 20 MB."""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_regions(path: Path) -> pd.DataFrame:
    """The region table: one row per Rfam hit, keyed by its ``esl-sfetch`` coordinate string."""
    table = pd.read_csv(path, sep="\t", dtype=str)
    missing = {"rfam_acc", "RNA_class", "esl_id"} - set(table.columns)
    if missing:
        raise SystemExit(f"{STEP}: {path} is missing the column(s) {sorted(missing)}. "
                         "This is not the region table the step expects.")
    duplicated = table["esl_id"].duplicated().sum()
    if duplicated:
        raise SystemExit(f"{STEP}: {path} repeats {duplicated} identifiers. Each region must appear "
                         "once, or a sequence could be counted under two categories.")
    return table


def read_identifiers(path: Path) -> List[str]:
    """FASTA identifiers in file order: the text up to the first space, as the tools cut it."""
    identifiers = []
    with path.open() as handle:
        for line in handle:
            if line.startswith(">"):
                identifiers.append(line[1:].split()[0])
    return identifiers


def read_excluded(path: Path) -> Set[str]:
    return {line.strip() for line in path.read_text().splitlines() if line.strip()}


def check_traceable(identifiers: List[str], table: pd.DataFrame, fasta: Path, regions: Path) -> None:
    """Refuse to count sequences whose category is not on record."""
    if len(identifiers) != len(set(identifiers)):
        raise SystemExit(f"{STEP}: {fasta} repeats an identifier, so a sequence would be counted "
                         "more than once.")
    orphans = sorted(set(identifiers) - set(table["esl_id"]))
    if orphans:
        raise SystemExit(
            f"{STEP}: {len(orphans)} sequence(s) of {fasta} are absent from {regions}, so their RNA "
            f"category is unknown; the first is {orphans[0]}.\n"
            "    The region table is the only record of which families and categories went into the\n"
            "    set, because the family selection was not scripted. Counting without it would put\n"
            "    numbers in the paper that nothing backs.")


def counts_per_class(table: pd.DataFrame, kept: Set[str], excluded: Set[str]) -> pd.DataFrame:
    """One row per RNA category and a total, through every stage of the reduction."""
    by_id = table.set_index("esl_id")
    rows: List[Dict] = []
    for rna_class, group in table.groupby("RNA_class", sort=True):
        in_class = set(group["esl_id"])
        after_cdhit = in_class & kept
        dropped = after_cdhit & excluded
        rows.append({
            "rna_class": rna_class,
            "regions": len(group),
            "families": group["rfam_acc"].nunique(),
            "sequences_after_cdhit": len(after_cdhit),
            "families_after_cdhit": by_id.loc[sorted(after_cdhit), "rfam_acc"].nunique()
            if after_cdhit else 0,
            "excluded_similar_to_training": len(dropped),
            "retained": len(after_cdhit) - len(dropped),
        })
    frame = pd.DataFrame(rows)
    total = {
        "rna_class": "TOTAL",
        "regions": int(frame["regions"].sum()),
        "families": table["rfam_acc"].nunique(),
        "sequences_after_cdhit": int(frame["sequences_after_cdhit"].sum()),
        "families_after_cdhit": by_id.loc[sorted(kept), "rfam_acc"].nunique() if kept else 0,
        "excluded_similar_to_training": int(frame["excluded_similar_to_training"].sum()),
        "retained": int(frame["retained"].sum()),
    }
    frame = pd.concat([frame, pd.DataFrame([total])], ignore_index=True)
    frame["excluded_share"] = (
        frame["excluded_similar_to_training"] / frame["sequences_after_cdhit"]).round(6)
    return frame


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--regions", type=Path, default=REGIONS)
    parser.add_argument("--fasta", type=Path, default=FASTA)
    parser.add_argument("--excluded", type=Path, default=EXCLUDED)
    parser.add_argument("--retained", type=Path, default=RETAINED,
                        help="optional cross-check: the FASTA left after the exclusion")
    parser.add_argument("--run", type=Path, default=None,
                        help="a run folder, to keep the counts with that run's other output "
                             "in <run>/s14_1_rfam_benchmark/")
    parser.add_argument("--out", type=Path, default=None,
                        help="where to write (default: <run>/s14_1_rfam_benchmark, or {OUT_DIR})")
    args = parser.parse_args(argv)

    banner(STEP, "the Rfam validation set, counted per RNA category")
    for path in (args.regions, args.fasta, args.excluded):
        need_file(path, f"the Rfam artefacts live in {RFAM_DIR}; the handoff note says where they "
                        "came from and what was copied")

    table = read_regions(args.regions)
    identifiers = read_identifiers(args.fasta)
    kept = set(identifiers)
    excluded = read_excluded(args.excluded)

    check_traceable(identifiers, table, args.fasta, args.regions)

    stray = sorted(excluded - kept)
    if stray:
        raise SystemExit(f"{STEP}: {len(stray)} excluded identifier(s) are not in {args.fasta}; the "
                         f"first is {stray[0]}. The exclusion list belongs to another set.")

    frame = counts_per_class(table, kept, excluded)

    out = args.out or (step_dir(args.run, __file__) if args.run else OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    counts_path = out / "rfam_benchmark_counts.csv"
    frame.to_csv(counts_path, index=False, quoting=csv.QUOTE_MINIMAL)

    meta = {
        "step": STEP,
        "rfam_release": RFAM_RELEASE,
        "cdhit": {"identity": CDHIT_IDENTITY, "coverage": CDHIT_COVERAGE,
                  "word_size": None, "version": None},
        "blast_exclusion": {"identity_pct": BLAST_IDENTITY, "query_coverage_pct": BLAST_COVERAGE},
        "regions_in_table": int(len(table)),
        "reported_before_cdhit": REPORTED_BEFORE_CDHIT,
        "unexplained_difference": int(len(table)) - REPORTED_BEFORE_CDHIT,
        "sequences_after_cdhit": len(kept),
        "excluded_similar_to_training": len(excluded),
        "retained": len(kept) - len(excluded),
        "families_in_table": int(table["rfam_acc"].nunique()),
        "sources": {},
    }
    for name, path in (("regions", args.regions), ("fasta", args.fasta),
                       ("excluded", args.excluded)):
        meta["sources"][name] = {"file": str(path), "bytes": path.stat().st_size,
                                 "sha256": digest(path)}

    if args.retained.is_file():
        retained_ids = set(read_identifiers(args.retained))
        expected = kept - excluded
        meta["retained_fasta"] = {
            "file": str(args.retained), "records": len(retained_ids),
            "agrees_with_exclusion": retained_ids == expected,
        }
        if retained_ids != expected:
            raise SystemExit(
                f"{STEP}: {args.retained} holds {len(retained_ids)} sequences but the FASTA minus "
                f"the exclusion list is {len(expected)}. Two of the three files disagree, so the "
                "chain the section describes cannot be reported as it stands.")

    meta_path = out / "rfam_benchmark_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(frame.to_string(index=False))
    print(f"\n{STEP}: {counts_path}")
    print(f"{STEP}: {meta_path}")
    if meta["unexplained_difference"]:
        print(f"{STEP}: the region table holds {len(table)} regions and the manuscript reports "
              f"{REPORTED_BEFORE_CDHIT} sequences before CD-HIT-EST, a difference of "
              f"{meta['unexplained_difference']} that nothing here explains.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
