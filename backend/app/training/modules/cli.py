"""Command line: ``python -m app.training.modules.cli build-table|compare|estimate|winner ...`` (run from backend/)."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd

from app.training import DEFAULT_SEED
from app.training.modules.dataset import (
    CLASS_TO_LABEL, build_table, count_records, group_summary, prepare_table, read_exclusions,
    sample_fasta_records, save_table, sha256_file, split_xy,
)
from app.training.modules.models import MODEL_NAMES
from app.training.modules.estimate import count_fasta_records, estimate, measure_fit_times
from app.training.modules.pipeline import compare_models, load_tuning, select_winner

# `compare` options that decide the table, the split and the CV: a --from-tuning run takes them
# from the search, so it fits on exactly the rows that were tuned on.
STAGE_ARGS = ("table", "coding_protein", "ncRNA", "neg_ratio", "sample_seed", "exclude_file", "seed", "test_size",
              "cv", "scoring", "stratify", "class_balance")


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
    comp.add_argument("--sample-seed", type=int, default=None,
                      help="seed of the --neg-ratio sample (default: --seed). Give it to keep the "
                           "sample fixed while changing the split seed, which --seed would also move")
    comp.add_argument("--save-sample", default=None,
                      help="write the --neg-ratio sample to this FASTA, so the exact subset used "
                           "can be archived and shared")
    comp.add_argument("--stratify", action=argparse.BooleanOptionalAction, default=True,
                      help="keep class proportions in the split and the CV folds (default: on)")
    comp.add_argument("--min-species-n", type=int, default=10,
                      help="sequences of EACH class a species needs to get precision/F1 in the per-species table")
    comp.add_argument("--class-balance", choices=("none", "auto", "tune"), default="none",
                      help="weight the minority class for an imbalanced run: auto fixes the weight at "
                           "n_negative/n_positive, tune lets the CV choose between that and 1 (doubles "
                           "the grid). Default none; use it whenever --neg-ratio leaves the classes skewed")
    comp.add_argument("--exclude-file", default=None,
                      help="text file of Ensembl assembly labels that must not enter training, one "
                           "per line, '#' for comments (see s02_exclude_overlap). A table cached "
                           "without the same exclusions is rebuilt, never reused")
    comp.add_argument("--out", required=True)
    comp.add_argument("--models", nargs="+", default=None, choices=MODEL_NAMES,
                      help="default: all, or with --from-tuning the models that search tuned")
    stage = comp.add_mutually_exclusive_group()
    stage.add_argument("--tune-only", action="store_true",
                       help="only the hyper-parameter search: writes tuning.csv and tuning/, no model "
                            "and no test metrics. Fit later with --from-tuning")
    stage.add_argument("--from-tuning", metavar="RUN_DIR",
                       help="skip the search and use the one in RUN_DIR (a --tune-only run). Data, "
                            f"split and CV options ({', '.join(STAGE_ARGS)}) are taken from it, and the "
                            "run refuses to start if the table or the split came out different")
    comp.add_argument("--cv", type=int, default=5)
    comp.add_argument("--scoring", default="f1", help="CV metric used to pick hyper-parameters")
    comp.add_argument("--min-f1", type=float, default=0.95,
                      help="if the best value is on a grid edge and CV score is below this, widen the grid once")
    comp.add_argument("--n-iter", type=int, default=None, help="random search size (default: full grid)")
    comp.add_argument("--test-size", type=float, default=0.2)
    comp.add_argument("--seed", type=int, default=DEFAULT_SEED)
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
    est.add_argument("--seed", type=int, default=DEFAULT_SEED)

    win = sub.add_parser("winner", help="Print the best model of a finished `compare` run")
    win.add_argument("run_dir", help="the run's --out folder")
    win.add_argument("--metric", default="cv_f1",
                     help="results.csv column to maximise (default cv_f1: train CV, never the test split)")
    args = parser.parse_args(argv)

    if args.command == "winner":
        try:
            row = select_winner(args.run_dir, args.metric)
        except (ValueError, FileNotFoundError) as exc:
            parser.exit(1, f"error: {exc}\n")
        print(row["model"])
        return 0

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
    tuned = None
    if args.from_tuning:
        try:
            tuned = load_tuning(args.from_tuning)
        except ValueError as exc:
            parser.exit(1, f"error: {exc}\n")
        stored = tuned.config.get("cli_args") or {}
        for key in STAGE_ARGS:
            given = getattr(args, key)
            if given != comp.get_default(key) and given != stored.get(key):
                parser.error(f"--{key.replace('_', '-')} comes from the search in {args.from_tuning} "
                             f"({stored.get(key)!r}): leave it out")
            setattr(args, key, stored.get(key))
        args.save_sample = None  # the search already wrote it, and the same seed draws the same bytes
    fasta_args = {cls: getattr(args, cls) for cls in CLASS_TO_LABEL}
    if any(fasta_args.values()) and not all(fasta_args.values()):
        parser.error("give both --coding_protein and --ncRNA, or neither")
    if not args.table and not all(fasta_args.values()):
        parser.error("give --table, or both FASTA files")
    exclude = frozenset(read_exclusions(args.exclude_file)) if args.exclude_file else frozenset()
    fasta, provenance = None, {}
    if exclude:
        # An exclusion is applied to FASTA headers, so it cannot be honoured from a cached table.
        # Refuse before announcing it: the announcement was once printed on a run that never applied it.
        if not all(fasta_args.values()):
            parser.error("--exclude-file needs both FASTA files: the exclusion is applied to their "
                         "headers while the table is built, so a cached table cannot honour it")
        provenance["excluded_assemblies"] = {
            "file": str(Path(args.exclude_file).resolve()),
            "sha256": sha256_file(args.exclude_file),
            "labels": sorted(exclude),
        }
        print(f"excluded from training: {', '.join(sorted(exclude))}")
    if all(fasta_args.values()):
        fasta = {cls: Path(p).read_bytes() for cls, p in fasta_args.items() if cls != "coding_protein"}
        source = Path(fasta_args["coding_protein"])
        if args.neg_ratio is None:
            fasta["coding_protein"] = source.read_bytes()
        else:
            k = round(args.neg_ratio * count_records(fasta_args["ncRNA"], exclude))
            sample_seed = args.seed if args.sample_seed is None else args.sample_seed
            fasta["coding_protein"] = sample_fasta_records(source, k, sample_seed, exclude)
            provenance["subsample"] = {
                "class": "coding_protein",
                "sampler": "app.training.modules.dataset.sample_fasta_records (reservoir, random.Random)",
                "seed": sample_seed, "k": k, "neg_ratio": args.neg_ratio,
                "source": str(source.resolve()), "source_sha256": sha256_file(source),
                "excluded_before_sampling": sorted(exclude),
            }
            print(f"coding_protein: sampled {k} sequences ({args.neg_ratio:g} per ncRNA), seed {sample_seed}")
            if args.save_sample:
                out_path = Path(args.save_sample)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(fasta["coding_protein"])
                provenance["subsample"]["saved_to"] = str(out_path.resolve())
                print(f"sample written: {out_path.resolve()}")
        provenance["fasta_sha256"] = {cls: hashlib.sha256(b).hexdigest() for cls, b in sorted(fasta.items())}
        provenance["source_paths"] = {cls: str(Path(p).resolve()) for cls, p in sorted(fasta_args.items())}
    else:
        if args.neg_ratio is not None:
            print("note: --neg-ratio only applies when building from FASTA; the table is used as is")
        if args.save_sample:
            parser.error("--save-sample needs the FASTA files and --neg-ratio")
    table, status = prepare_table(args.table, fasta, provenance or None, exclude=exclude)
    summary = group_summary(table)
    print(f"table {status}: {summary}")
    for cls, st in (table.attrs.get("parse_stats") or {}).items():
        if st["skipped_invalid"] or st["skipped_short"]:
            print(f"{cls}: kept {st['kept']}, EXCLUDED {st['skipped_invalid']} with characters outside "
                  f"ACGTUN {st['offending_chars']} and {st['skipped_short']} shorter than 3 nt")
        if st.get("skipped_excluded"):
            print(f"{cls}: {st['skipped_excluded']} records dropped by --exclude-file")
    if summary["rows_with_group"] < summary["rows"]:
        print("WARNING: some rows have no group; the split will NOT be grouped by species")
    X, y, groups = split_xy(table)
    models = args.models or (None if tuned else list(MODEL_NAMES))
    result = compare_models(
        X, y, groups, models, args.test_size, args.cv, args.scoring, n_iter=args.n_iter, min_f1=args.min_f1,
        stratify=args.stratify, min_species_n=args.min_species_n, class_balance=args.class_balance,
        seed=args.seed, n_jobs=args.n_jobs, output_dir=args.out, tune_only=args.tune_only, tuned=tuned,
        extra_config={"cli_args": {key: getattr(args, key) for key in STAGE_ARGS}},
    )
    sp = result.config["species_summary"]
    print(f"species: {sp}")
    wide = ["best_params", "grid_edges", "grid_edges_after"]  # kept in results.csv, too wide to print
    print(result.results.drop(columns=[c for c in wide if c in result.results.columns])
          .round(4).to_string(index=False))
    if args.tune_only:
        print(f"search saved in {args.out}; fit it with: compare --from-tuning {args.out} --out <dir>")
        return 0
    for row in result.results.itertuples():
        if row.f1 < row.f1_default:
            print(f"WARNING: {row.model} scores F1 {row.f1:.4f} at its chosen cutoff {row.threshold:.6g} but "
                  f"{row.f1_default:.4f} at the default {row.default_threshold:g}. The cutoff is picked on "
                  "out-of-fold TRAIN predictions, so a small gap can be chance, but a large one means the "
                  "cutoff did not transfer: check it before reporting or deploying this model.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
