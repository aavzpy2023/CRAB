"""Step 18 — make one finished run the run of record: the model the web serves and the paper quotes.

Training writes only under ``runs/``, so a new run changes neither the application nor the
inventory by itself: a trial must not replace the published model by accident. This step is the
deliberate act, and the only one needed. It copies the run's booster over ``app/models/Bacteria.pkl``
and writes the run's name into ``Bacteria.json``, which is the one place that name is kept. Then
it writes the run's inventory again (step 15), complete now that the scoring steps have been run.

Steps 0 and 6 say so when the run they finish is not the published one.

What it cannot do is rewrite the manuscript, so it ends by naming what is left to do by hand.

Run it from ``backend/``::

    python -m app.training.s18_publish_run                 # offers the newest finished run
    python -m app.training.s18_publish_run --run app/training/runs/<date>_<time>
"""
import argparse
import shutil
import sys
from pathlib import Path

try:
    from app.training.modules.steps import (MODELS, RUNS, banner, check_packages, confirm, finished_runs,
                                            need_file, published_launch, require_backend_cwd)
    from app.training.s15_artifact_inventory import main as write_inventory
    from app.utils.model_loader import load_metadata, write_metadata
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s18_publish_run\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s18"


def describe(launch: Path) -> str:
    """The two scores that say whether a run is worth publishing, or that it is not here."""
    import pandas as pd

    table = launch / "full" / "results.csv"
    if not launch.name or not table.is_file():
        return "not on this machine"
    row = pd.read_csv(table).iloc[0]
    return f"cross-validated F1 {row['cv_f1']:.5f}, test F1 {row['f1']:.5f}, cutoff {row['threshold']:.6f}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=None,
                        help="the launch folder holding full/ (default: the newest finished one)")
    parser.add_argument("--yes", action="store_true", help="answer the confirmation in advance")
    args = parser.parse_args(argv)

    require_backend_cwd()
    check_packages()
    banner(STEP, "publish a run: the web's model and the paper's run of record")

    launch = args.run
    if launch is None:
        runs = finished_runs("full")
        if not runs:
            raise SystemExit("No finished full run in runs/: run step 6 first")
        launch = runs[0].parent
    if launch.name == "full":
        launch = launch.parent
    if launch.resolve().parent != RUNS.resolve():
        raise SystemExit(f"{STEP}: {launch} is not a launch folder of {RUNS}/")
    need_file(launch / "full" / "run_config.json", "the full run did not finish")
    booster = need_file(launch / "full" / "models" / "xgboost_booster.pkl",
                        "only an XGBoost run exports the booster the API serves")
    card = load_metadata(booster)

    current = published_launch()
    print(f"   published now: {current or 'none'}  ({describe(RUNS / current)})")
    print(f"   to publish:    {launch.name}  ({describe(launch)})")
    if launch.name == current:
        print("   It is already the published run; nothing to do. Its inventory is redone by step 15.")
        return 0
    if not args.yes:
        if not sys.stdin.isatty():
            raise SystemExit("   Nothing published: there is no terminal to ask. Add --yes to go ahead.")
        if not confirm("\n   Replace the published model?", "no"):
            print("   Nothing published.")
            return 0

    published = MODELS / "Bacteria.pkl"
    shutil.copy2(booster, published)
    write_metadata(published, **{**card, "organism": "Bacteria", "run": launch.name})
    code = write_inventory(["--run", str(launch)])
    print(f"\n   {published} and its .json now come from {launch.name}. Left to do by hand:")
    print("     1. replace every number and figure in the manuscript: they are the previous run's")
    print("     2. commit app/models/ and the run together")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
