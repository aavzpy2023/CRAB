"""Step 30 — what the model does to short sequences, which is where the motivation lies.

The introduction is about sORFs, overlapping genes and regulatory transcripts, all of them short,
and the reported F1 is a single number over records whose median length is far above them. A
reviewer asks the obvious question: does 0.9586 hold for a 90-nucleotide record? This step answers
it by length bin, for both classes, and refits nothing.

**Where the numbers come from.** The out-of-fold probabilities the training saved under ``oof/``,
at the run's own cutoff — each sequence scored by the fold's own model, which never saw it — joined
to the length of every record. Precision, recall and F1 are read inside each bin, and so is the
average precision, which unlike F1 does not depend on where the cutoff sits.

**Why the length has to be rebuilt.** The training table holds 64 frequencies and no length: a
frequency is a count divided by the number of triplets, so the length is not recoverable from it.
The two FASTA files are read again in the order ``build_table`` read them — ncRNA first, then
coding, dropping the same declared exclusions — and the result is **checked row for row against the
labels and species of the table itself**. If one record is out of place the check fails and the step
refuses: a length attributed to the wrong probability would be worse than no table at all.

The rebuilt lengths are cached as ``datasets/table_full_lengths.csv.gz``, three columns and a few
megabytes, which is also everything step 29 needs from the table.

Run it from ``backend/``::

    python -m app.training.s30_length_performance
    python -m app.training.s30_length_performance --run app/training/runs/<date>_<time>/full

Reading 4.3 GB of FASTA takes a few minutes the first time and nothing afterwards.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

try:
    from app.training.modules.dataset import (GROUP_COLUMN, LABEL_COLUMN, assembly_from_header,
                                              is_excluded, read_exclusions, species_from_header)
    from app.utils.validators import clean_sequence
    from app.training.modules.steps import (DATA, banner, finished_runs, need_file,
                                            require_backend_cwd, step_dir)
    from app.training.s23_fold_composition import fold_rows, load_labels, read_config, read_cutoffs
    from app.training.s29_species_dispersion import oof_calls
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    raise SystemExit(
        "s30: run it from backend/ as a module: python -m app.training.s30_length_performance"
    ) from exc

STEP = "s30"

MODEL = "xgboost"

#: Upper bound of each bin, in nucleotides; the last one holds everything above.
BOUNDS = (100, 200, 300, 500, 1000)

#: Sequences shorter than this are dropped by ``build_table``, so they are not in the table either.
MIN_SEQUENCE_LENGTH = 3

#: Classes in the order ``build_table`` was given them: the table begins with the ncRNA rows.
CLASS_FASTA = (("ncRNA", 1, "ncRNA.fasta"), ("coding_protein", 0, "cRNA_full.fasta"))


def bin_label(length: int) -> str:
    """The bin a length falls in, written as the paper would print it."""
    low = 1
    for bound in BOUNDS:
        if length <= bound:
            return f"{low}-{bound}"
        low = bound + 1
    return f">{BOUNDS[-1]}"


def stream_lengths(path: Path, label: int, exclude: frozenset):
    """``(label, species, length)`` of every record the table kept, in the file's own order.

``iter_clean_records`` takes the whole payload in memory, which is 4.3 GB for the coding FASTA,
    so the records are streamed from disk here instead; the acceptance rule itself is not
    reimplemented but taken from ``clean_sequence``, the function that built the table, because the
    seven coding records it refuses for characters outside ACGTUN are seven rows of difference. The
    caller checks the result against the table rather than trusting any of this.
    """
    from Bio import SeqIO

    with path.open(encoding="utf-8") as handle:
        for record in SeqIO.parse(handle, "fasta"):
            try:
                sequence = clean_sequence(str(record.seq))
            except ValueError:  # characters outside ACGTUN: seven of the coding records
                continue
            if len(sequence) < MIN_SEQUENCE_LENGTH:
                continue
            header = str(record.id)
            if is_excluded(assembly_from_header(header), exclude):
                continue
            yield label, species_from_header(header), len(sequence)


def build_lengths(cache: Path, exclude: frozenset, fasta: dict) -> Path:
    """Write the cache of ``label,group,length``, in the table's row order."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with gzip.open(cache, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([LABEL_COLUMN, GROUP_COLUMN, "length"])
        for class_name, label, _ in CLASS_FASTA:
            path = need_file(fasta[class_name], "the FASTA the run was built from")
            print(f"   reading {path} ...", flush=True)
            for row in stream_lengths(path, label, exclude):
                writer.writerow(row)
                written += 1
    print(f"   {written:,} records")
    return cache


def check_against_table(cache: Path, y, groups) -> None:
    """Refuse a cache that is not the table's own rows, in the table's own order."""
    import pandas as pd

    rebuilt = pd.read_csv(cache)
    if len(rebuilt) != len(y):
        raise SystemExit(f"{STEP}: {cache} holds {len(rebuilt):,} records and the table has {len(y):,}; "
                         "the FASTA files are not the ones this run was built from")
    same_label = rebuilt[LABEL_COLUMN].to_numpy() == y
    same_group = rebuilt[GROUP_COLUMN].to_numpy() == groups
    if not same_label.all() or not same_group.all():
        first = int((~(same_label & same_group)).argmax())
        raise SystemExit(
            f"{STEP}: {cache} disagrees with the table at row {first:,} "
            f"(label {rebuilt[LABEL_COLUMN][first]} and species {rebuilt[GROUP_COLUMN][first]} here, "
            f"{y[first]} and {groups[first]} in the table). The records are not in the table's order, "
            "so no length can be attributed to a probability. Delete the cache and rebuild it.")


def distribution(lengths, label: str) -> dict:
    """The length distribution of one class, which the manuscript never reports."""
    import numpy as np

    return {
        "class": label,
        "n": int(len(lengths)),
        "min": int(lengths.min()), "p10": float(np.percentile(lengths, 10)),
        "median": float(np.median(lengths)), "mean": float(lengths.mean()),
        "p90": float(np.percentile(lengths, 90)), "max": int(lengths.max()),
        "at_or_below_100": float((lengths <= 100).mean()),
        "at_or_below_300": float((lengths <= 300).mean()),
    }


def bin_rows(y, pred, scores, lengths) -> list:
    """One row per length bin: what the model does there, and how much of each class is in it."""
    from sklearn.metrics import average_precision_score

    rows = []
    labels = [f"{low}-{bound}" for low, bound in zip((1, *(b + 1 for b in BOUNDS)), BOUNDS)]
    labels.append(f">{BOUNDS[-1]}")
    edges = [(1, BOUNDS[0])]
    edges += [(low + 1, high) for low, high in zip(BOUNDS, BOUNDS[1:])]
    edges.append((BOUNDS[-1] + 1, None))
    for name, (low, high) in zip(labels, edges):
        inside = (lengths >= low) if high is None else ((lengths >= low) & (lengths <= high))
        truth, guess = y[inside], pred[inside]
        n1, n0 = int((truth == 1).sum()), int((truth == 0).sum())
        tp = int(((guess == 1) & (truth == 1)).sum())
        fp = int(((guess == 1) & (truth == 0)).sum())
        fn = int(((guess == 0) & (truth == 1)).sum())
        rows.append({
            "bin_nt": name,
            "n": int(inside.sum()), "n_ncRNA": n1, "n_coding": n0,
            "ncRNA_share": n1 / int(inside.sum()) if inside.any() else float("nan"),
            "recall_ncRNA": tp / n1 if n1 else float("nan"),
            "fpr_coding": fp / n0 if n0 else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
            "average_precision": (float(average_precision_score(truth, scores[inside]))
                                  if n1 and n0 else float("nan")),
        })
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, help="training phase to describe (default: the newest full one)")
    parser.add_argument("--table", type=Path, help="training table, or its label and group columns")
    parser.add_argument("--model", default=MODEL, help=f"model to read out-of-fold (default: {MODEL})")
    parser.add_argument("--lengths", type=Path, default=DATA / "table_full_lengths.csv.gz",
                        help="cache of label, group and length in the table's order")
    parser.add_argument("--ncRNA", type=Path, default=DATA / "ncRNA.fasta")
    parser.add_argument("--coding", type=Path, default=DATA / "cRNA_full.fasta")
    parser.add_argument("--exclude-file", type=Path, default=DATA / "excluded_assemblies.txt")
    parser.add_argument("--rebuild", action="store_true", help="read the FASTA again even if the cache is there")
    parser.add_argument("--out", type=Path, help="where to write (default: <run>/s30_length_performance)")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, "performance by sequence length")

    import numpy as np
    import pandas as pd

    run = args.run
    if run is None:
        runs = finished_runs("full")
        if not runs:
            raise SystemExit("no finished full run; name one with --run")
        run = runs[0]
    config = read_config(run)

    table = args.table or Path(config.get("cli_args", {}).get("table", ""))
    if not table or not Path(table).is_file():
        table = args.lengths if args.lengths.is_file() else None
        if table is None:
            raise SystemExit(f"{STEP}: {run}'s own table is not here; name it with --table, or its "
                             "label and group columns alone")
    y, groups = load_labels(need_file(Path(table)))

    if args.rebuild or not args.lengths.is_file():
        exclude = frozenset(read_exclusions(args.exclude_file))
        build_lengths(args.lengths, exclude, {"ncRNA": args.ncRNA, "coding_protein": args.coding})
    check_against_table(args.lengths, y, groups)
    lengths = pd.read_csv(args.lengths, usecols=["length"])["length"].to_numpy()

    _, splits, train_idx, _ = fold_rows(y, groups, config)
    cutoffs = read_cutoffs(run)
    y_train = y[train_idx]
    pred, cutoff = oof_calls(run, args.model, y_train, cutoffs)
    scores = np.load(run / "oof" / f"{args.model}.npz")["scores"]
    length_train = lengths[train_idx]

    rows = bin_rows(y_train, pred, scores, length_train)
    spread = [distribution(lengths[y == 1], "ncRNA"), distribution(lengths[y == 0], "coding_protein")]

    out = args.out or step_dir(run, __file__)
    out.mkdir(parents=True, exist_ok=True)
    bins = pd.DataFrame(rows)
    bins_path = out / "length_performance.csv"
    bins.to_csv(bins_path, index=False)
    spread_path = out / "length_distribution.csv"
    pd.DataFrame(spread).to_csv(spread_path, index=False)
    meta = {
        "step": STEP, "run": str(run), "model": args.model, "threshold": cutoff,
        "lengths": {"file": str(args.lengths), "checked_against": str(table)},
        "partition": {"sequences": int(len(train_idx)), "folds": len(splits)},
        "bounds_nt": list(BOUNDS),
        "distribution": spread,
    }
    meta_path = out / "length_performance_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print("\n   length of the records, by class:")
    print(pd.DataFrame(spread).to_string(index=False))
    print("\n   out of fold, by length:")
    print(bins.to_string(index=False))
    print(f"\n{STEP}: {bins_path}\n{STEP}: {spread_path}\n{STEP}: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
