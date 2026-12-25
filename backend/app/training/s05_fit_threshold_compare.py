"""Step 5 — fit the three models from step 4, set each one's cutoff, and compare them.

This is where phase 1 produces its answer. Each model is fitted on the training split with its best
parameters, its decision cutoff is taken from out-of-fold predictions on that same training split,
and only then is it measured on the test split, once.

The fit reuses the search's data and split exactly: the command refuses to start if the table or the
settings differ from the ones the search ran on, so a comparison can never be made of models that
saw different data.

Output in ``runs/balanced_fit_<date>/``: ``results.csv`` with one row per model, the fitted models,
and the per-species tables. Step 5.1 reads ``results.csv`` to name the winner.

Run it from ``backend/``::

    python -m app.training.s05_fit_threshold_compare --from app/training/runs/<date>_<time>/balanced_tune
    python -m app.training.s05_fit_threshold_compare            # takes the newest finished search
"""
import argparse
from pathlib import Path

try:
    from app.training.modules.steps import (
        RUNS, banner, check_packages, default_jobs, finished_runs, launch_dir, require_backend_cwd,
        run_cli,
    )
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s05_fit_threshold_compare\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s05"


def newest_search() -> Path:
    """The most recent finished search, so the usual case needs no argument."""
    searches = finished_runs("*tune*")
    if not searches:
        raise SystemExit("No finished search in runs/: run step 4 first "
                         "(python -m app.training.s04_tune_hyperparameters)")
    print("   finished searches, newest first:")
    for path in searches[:5]:
        print(f"     {path}")
    return searches[0]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="source", type=Path, default=None,
                        help="the search folder to fit from (default: the newest finished one)")
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--run", type=Path, default=None,
                        help="the launch folder to write inside (default: the search's own)")
    parser.add_argument("--out", type=Path, default=None, help="the phase folder itself, named freely")
    args = parser.parse_args(argv)

    require_backend_cwd()
    check_packages()
    banner(STEP, "fit the models from the search, set their cutoffs and compare them")

    source = args.source or newest_search()
    if not (source / "run_config.json").is_file():
        raise SystemExit(f"Not a finished search: {source} (no run_config.json)")

    # Name the fit after the experiment the search belongs to: balanced_tune -> balanced_fit.
    experiment = source.name.split("_tune")[0]
    # The fit belongs to the launch its search belongs to; a search from the old flat layout,
    # whose parent is runs/ itself, has no launch to join, so it opens one.
    launch = args.run or (source.parent if source.parent != RUNS else launch_dir())
    out = args.out or launch / f"{experiment}_fit"
    jobs = args.n_jobs or default_jobs()

    code = run_cli(["compare", "--from-tuning", source, "--out", out, "--n-jobs", jobs],
                   log=Path(f"{out}.txt"), title=f"fit from {source}, log {out}.txt")
    if code == 0:
        print(f"\n   next: python -m app.training.s05_1_select_winner {out}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
