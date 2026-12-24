"""Step 5.1 — name the winning algorithm of phase 1.

The winner is the model with the highest cross-validated F1 **on the training split**, never the
highest F1 on the test split. That is the whole point: if the test split chose the algorithm, the
test split would no longer be an independent measure of it, and every number in phase 2 would be
optimistic by an unknown amount.

It refuses a run that has no ``run_config.json``, because that file is written only once every model
has finished: ranking a partial ``results.csv`` would pick the best among whichever models happened
to be done.

Prints the model's name on its own line, so step 6 can take it directly.

Run it from ``backend/``::

    python -m app.training.s05_1_select_winner app/training/runs/<date>_<time>/balanced_fit
"""
import argparse
from pathlib import Path

try:
    from app.training.modules.steps import banner, check_packages, finished_runs, require_backend_cwd
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s05_1_select_winner\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s05_1"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path, nargs="?", default=None,
                        help="the finished phase 1 run (default: the newest balanced fit)")
    parser.add_argument("--quiet", action="store_true", help="print only the model name")
    args = parser.parse_args(argv)

    require_backend_cwd()
    check_packages()
    from app.training.modules.pipeline import select_winner

    run_dir = args.run_dir
    if run_dir is None:
        candidates = finished_runs("balanced_fit*") or finished_runs("balanced*")
        if not candidates:
            raise SystemExit("No finished phase 1 run in runs/: run step 5 first")
        run_dir = candidates[0]

    row = select_winner(run_dir)
    if not args.quiet:
        banner(STEP, "the winning algorithm of phase 1")
        print(f"   run: {run_dir}")
        print(f"   chosen by cross-validated F1 on the training split: {row['cv_f1']:.4f}")
        if "f1" in row:
            print(f"   its F1 on the test split (reported, not used to choose): {row['f1']:.4f}")
        print()
    print(row["model"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
