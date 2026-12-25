"""Step 4 — search the hyper-parameters of each candidate model on the balanced set.

This step only searches: it writes the best parameters it found for every model and stops. It does
not fit a final model and it does not touch the test split, so nothing here can be accused of having
seen the data it is later judged on.

The search is a grid, cross-validated in 5 folds, scored by F1, and the folds are grouped by species
so that two strains of one species never sit in different folds. Its output goes to
``runs/balanced_tune_<date>/`` as ``tuning.csv`` plus one ``tuning/<model>.joblib`` per model.

Step 5 fits and evaluates from exactly this output. Splitting the two means the long search is paid
once and the fit can be repeated without searching again.

Run it from ``backend/``::

    python -m app.training.s04_tune_hyperparameters
    python -m app.training.s04_tune_hyperparameters --models xgboost random_forest svm --n-jobs 8
"""
import argparse
from pathlib import Path

try:
    from app.training import DEFAULT_SEED
    from app.training.modules.models import MODEL_NAMES
    from app.training.s03_sample_balanced import sample_path
    from app.training.s02_exclude_overlap import EXCLUSIONS_FILE
    from app.training.modules.steps import (
        DATA, banner, check_packages, default_jobs, launch_dir, need_file, require_backend_cwd,
        run_cli,
    )
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s04_tune_hyperparameters\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s04"


def coding_input(seed: int) -> Path:
    """The balanced sample if step 3 drew it, else the full FASTA, which the command subsamples.

    A reader who downloaded the published sample has no ``cRNA_full.fasta`` at all, and must still be
    able to run this step; the table comes out identical either way, because the bytes are the same.
    """
    sample = sample_path(seed)
    if sample.is_file():
        return sample
    return need_file(DATA / "cRNA_full.fasta",
                     f"run step 3 first, or put {sample.name} in datasets/")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", nargs="+", default=list(MODEL_NAMES), choices=list(MODEL_NAMES))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--cv", type=int, default=5, help="cross-validation folds")
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--run", type=Path, default=None,
                        help="the launch folder to write inside (default: a new runs/<date>_<time>)")
    parser.add_argument("--out", type=Path, default=None, help="the phase folder itself, named freely")
    args = parser.parse_args(argv)

    require_backend_cwd()
    check_packages()
    banner(STEP, "hyper-parameter search on the balanced set")

    coding = coding_input(args.seed)
    ncrna = need_file(DATA / "ncRNA.fasta")
    out = args.out or (args.run or launch_dir()) / "balanced_tune"
    jobs = args.n_jobs or default_jobs()

    argv_cli = [
        "compare", "--tune-only",
        "--coding_protein", coding, "--ncRNA", ncrna,
        "--table", DATA / f"table_balanced_seed{args.seed}.csv",
        "--models", *args.models,
        "--out", out, "--test-size", 0.2, "--cv", args.cv,
        "--min-f1", 0.95, "--min-species-n", 10, "--seed", args.seed, "--n-jobs", jobs,
    ]
    if EXCLUSIONS_FILE.is_file():
        # Step 2 declared what must not train; without this the search would tune on excluded rows.
        argv_cli += ["--exclude-file", EXCLUSIONS_FILE]
    if coding.name.startswith("cRNA_full"):
        # Drawing inside the command keeps the 1:1 ratio when step 3 was skipped.
        argv_cli += ["--neg-ratio", 1, "--sample-seed", args.seed, "--save-sample", sample_path(args.seed)]

    code = run_cli(argv_cli, log=Path(f"{out}.txt"), title=f"search, {jobs} threads, log {out}.txt")
    if code == 0:
        print(f"\n   next: python -m app.training.s05_fit_threshold_compare --from {out}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
