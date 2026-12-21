"""Command line: ``python -m app.training.cli build-table|compare ...`` (run from backend/)."""
import argparse
from pathlib import Path

import pandas as pd

from app.training.dataset import (
    CLASS_TO_LABEL, build_table, group_summary, prepare_table, sample_fasta_records, save_table, split_xy,
)
from app.training.models import MODEL_NAMES
from app.training.estimate import count_fasta_records, estimate, measure_fit_times
from app.training.pipeline import compare_models

DEFAULT_BASELINE = Path(__file__).resolve().parents[1] / "models" / "Bacteria.pkl"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="CRAB model training")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build-table", help="FASTA files -> features table (CSV)")
    for cls in CLASS_TO_LABEL:
        build.add_argument(f"--{cls}", required=True, help=f"FASTA of class {cls}")
    build.add_argument("--out", required=True)

    comp = sub.add_parser("compare", help="Tune, refit and compare the models")
    comp.add_argument("--table", help="table CSV: loaded if it exists (and matches the FASTA, if given), else built and saved here")
    for cls in CLASS_TO_LABEL:
        comp.add_argument(f"--{cls}", help=f"FASTA of class {cls} (builds the table when needed)")
    comp.add_argument("--neg-ratio", type=float, default=None,
                      help="use a random sample of coding_protein with this many sequences per ncRNA "
                           "(default: all). Streams the FASTA, so huge files are fine")
    comp.add_argument("--stratify", action=argparse.BooleanOptionalAction, default=True,
                      help="keep class proportions in the split and the CV folds (default: on)")
    comp.add_argument("--min-species-n", type=int, default=10,
                      help="sequences of EACH class a species needs to get precision/F1 in the per-species table")
    comp.add_argument("--baseline", nargs="?", const=str(DEFAULT_BASELINE), default=None,
                      help="also score the authors' xgboost Booster on the same test set (bare flag uses "
                           "app/models/Bacteria.pkl). Off by default: it was probably trained on these "
                           "sequences, so its test scores are optimistic and not comparable with the tuned models")
    comp.add_argument("--class-balance", choices=("none", "auto", "tune"), default="none",
                      help="weight the minority class for an imbalanced run: auto fixes the weight at "
                           "n_negative/n_positive, tune lets the CV choose between that and 1 (doubles "
                           "the grid). Default none; use it whenever --neg-ratio leaves the classes skewed")
    comp.add_argument("--out", required=True)
    comp.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    comp.add_argument("--cv", type=int, default=5)
    comp.add_argument("--scoring", default="f1", help="CV metric used to pick hyper-parameters")
    comp.add_argument("--min-f1", type=float, default=0.95,
                      help="if the best value is on a grid edge and CV score is below this, widen the grid once")
    comp.add_argument("--n-iter", type=int, default=None, help="random search size (default: full grid)")
    comp.add_argument("--test-size", type=float, default=0.2)
    comp.add_argument("--seed", type=int, default=42)
    comp.add_argument("--n-jobs", type=int, default=None, help="threads (default: all but 2)")
    est = sub.add_parser("estimate", help="Estimate the run time of `compare` for a given data size")
    est.add_argument("--table", required=True, help="existing table used to time small fits")
    for cls in CLASS_TO_LABEL:
        est.add_argument(f"--{cls}", help=f"FASTA of class {cls}: its records are counted for the target size")
    est.add_argument("--target-rows", type=int, help="total sequences, instead of counting the FASTA files")
    est.add_argument("--neg-ratio", type=float, default=None, help="coding_protein sequences per ncRNA to estimate for")
    est.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=MODEL_NAMES)
    est.add_argument("--sizes", nargs="+", type=int, default=[1000, 2000, 4000, 8000])
    est.add_argument("--cv", type=int, default=5)
    est.add_argument("--test-size", type=float, default=0.2)
    est.add_argument("--n-iter", type=int, default=None)
    est.add_argument("--n-jobs", type=int, default=None)
    est.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.command == "estimate":
        fasta_args = [getattr(args, cls) for cls in CLASS_TO_LABEL]
        if args.target_rows is None and not all(fasta_args):
            parser.error("give --target-rows, or both FASTA files to count")
        total = args.target_rows or sum(count_fasta_records(p) for p in fasta_args)
        if args.neg_ratio is not None and all(fasta_args):
            total = round(count_fasta_records(args.ncRNA) * (1 + args.neg_ratio))
        print(f"target size: {total} sequences")
        times = measure_fit_times(pd.read_csv(args.table), args.models, args.sizes, args.seed)
        result = estimate(times, total, args.cv, args.test_size, args.n_iter, args.n_jobs, args.seed)
        print(result.to_string(index=False))
        print("Rough range from small measured fits (power-law extrapolation); real time can differ.")
        return 0

    if args.command == "build-table":
        fasta = {cls: Path(getattr(args, cls)).read_bytes() for cls in CLASS_TO_LABEL}
        save_table(build_table(fasta), args.out)
        return 0
    fasta_args = {cls: getattr(args, cls) for cls in CLASS_TO_LABEL}
    if any(fasta_args.values()) and not all(fasta_args.values()):
        parser.error("give both --coding_protein and --ncRNA, or neither")
    if not args.table and not all(fasta_args.values()):
        parser.error("give --table, or both FASTA files")
    fasta = None
    if all(fasta_args.values()):
        fasta = {cls: Path(p).read_bytes() for cls, p in fasta_args.items() if cls != "coding_protein"}
        if args.neg_ratio is None:
            fasta["coding_protein"] = Path(fasta_args["coding_protein"]).read_bytes()
        else:
            k = round(args.neg_ratio * count_fasta_records(fasta_args["ncRNA"]))
            fasta["coding_protein"] = sample_fasta_records(fasta_args["coding_protein"], k, args.seed)
            print(f"coding_protein: sampled {k} sequences ({args.neg_ratio:g} per ncRNA)")
    elif args.neg_ratio is not None:
        print("note: --neg-ratio only applies when building from FASTA; the table is used as is")
    table, status = prepare_table(args.table, fasta)
    summary = group_summary(table)
    print(f"table {status}: {summary}")
    if summary["rows_with_group"] < summary["rows"]:
        print("WARNING: some rows have no group; the split will NOT be grouped by species")
    X, y, groups = split_xy(table)
    baseline = args.baseline if args.baseline and Path(args.baseline).exists() else None
    if args.baseline and baseline is None:
        print(f"WARNING: baseline {args.baseline} not found; continuing without it")
    result = compare_models(
        X, y, groups, args.models, args.test_size, args.cv, args.scoring, n_iter=args.n_iter, min_f1=args.min_f1,
        stratify=args.stratify, min_species_n=args.min_species_n, baseline_model=baseline,
        class_balance=args.class_balance,
        seed=args.seed, n_jobs=args.n_jobs, output_dir=args.out,
    )
    sp = result.config["species_summary"]
    print(f"species: {sp}")
    print(result.results.drop(columns=["best_params", "grid_edges"]).round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
