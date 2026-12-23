"""Step 6 — phase 2: train the winning algorithm on the whole dataset.

Phase 1 chose the algorithm on a balanced set, because an SVM cannot be fitted on millions of rows.
Phase 2 takes that one algorithm and trains it on everything: all ~4.3 M coding sequences and all
ncRNA, which is roughly 141 coding sequences per ncRNA. That imbalance is the real one, the one the
deployed model will meet, so the minority class is weighted (``--class-balance auto``) instead of
being balanced away.

The model is never written into this script by hand: it is read from the phase 1 run with step 5.1,
so the file you are reading cannot drift from the experiment that justified it.

This is the long step. On a laptop expect hours, and the table alone needs several GB of RAM.

The coding FASTA is a path you give with ``--coding``, never a download: it is published on Zenodo,
and a reader fetches it once and points this step at wherever they put it.

Run it from ``backend/``::

    python -m app.training.s06_train_full                  # winner of the newest phase 1 run
    python -m app.training.s06_train_full --from runs/balanced_fit_20261222_1612
    python -m app.training.s06_train_full --model xgboost  # only if you already know which one
"""
import argparse
from pathlib import Path

try:
    from app.training import DEFAULT_SEED
    from app.training.modules.models import MODEL_NAMES
    from app.training.s02_exclude_overlap import EXCLUSIONS_FILE
    from app.training.modules.steps import (
        DATA, RUNS, banner, check_packages, default_jobs, finished_runs, need_file, require_backend_cwd,
        run_cli, stamp, warn_if_huge,
    )
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s06_train_full\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s06"


def resolve_model(model: str | None, source: Path | None) -> tuple[str, str]:
    """The algorithm to train, and in one phrase where it came from, for the log's first line."""
    if model:
        return model, "given with --model"
    from app.training.modules.pipeline import select_winner

    run_dir = source
    if run_dir is None:
        candidates = finished_runs("balanced_fit_*") or finished_runs("balanced_*")
        if not candidates:
            raise SystemExit("No finished phase 1 run in runs/: run step 5, or pass --model NAME")
        run_dir = candidates[0]
    return str(select_winner(run_dir)["model"]), f"winner of {run_dir}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--model", choices=list(MODEL_NAMES), help="skip the lookup and train this one")
    group.add_argument("--from", dest="source", type=Path, help="the phase 1 run to read the winner from")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--coding", type=Path, default=DATA / "cRNA_full.fasta",
                        help="path to the complete coding FASTA, wherever you downloaded it")
    parser.add_argument("--ncRNA", dest="ncrna", type=Path, default=DATA / "ncRNA.fasta")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    require_backend_cwd()
    check_packages()
    banner(STEP, "train the winner on the whole dataset")

    model, origin = resolve_model(args.model, args.source)
    coding = need_file(args.coding, "phase 2 needs the complete coding FASTA")
    ncrna = need_file(args.ncrna)
    warn_if_huge(coding)
    out = args.out or RUNS / f"full_{stamp()}"
    jobs = args.n_jobs or default_jobs()
    print(f"   model: {model} ({origin})")

    exclusions = ["--exclude-file", EXCLUSIONS_FILE] if EXCLUSIONS_FILE.is_file() else []
    code = run_cli(
        ["compare", "--coding_protein", coding, "--ncRNA", ncrna, "--table", DATA / "table_full.csv",
         "--models", model, "--class-balance", "auto", "--out", out,
         "--test-size", 0.2, "--cv", args.cv, "--min-f1", 0.95, "--min-species-n", 10,
         "--seed", args.seed, "--n-jobs", jobs, *exclusions],
        log=Path(f"{out}.txt"), title=f"{model} on the full data, {jobs} threads, log {out}.txt")
    if code == 0:
        print(f"\n   next: python -m app.training.s07_validate_external --run {out}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
