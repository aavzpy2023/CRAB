"""Step 3.1 — estimate how long the training is going to take, before starting it.

A convenience, not part of the protocol: nothing downstream depends on it. It times one fit of each
model at a few small sizes, fits a power law to those times and extrapolates to the real size, so a
run that would take days is not discovered three hours in.

Treat the number as an order of magnitude. On the medium run the estimate came out about twice too
low, the SVM worst of all, because the cost of an SVM grows faster than the fitted curve.

Run it from ``backend/``::

    python -m app.training.s03_1_estimate_runtime --table app/training/datasets/table_small.csv
"""
import argparse
from pathlib import Path

try:
    from app.training import DEFAULT_SEED
    from app.training.modules.steps import DATA, banner, check_packages, need_file, require_backend_cwd, run_cli
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s03_1_estimate_runtime\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s03_1"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", type=Path, default=DATA / "table_small.csv",
                        help="an existing small table, used only to time short fits")
    parser.add_argument("--coding", type=Path, default=DATA / "cRNA_full.fasta",
                        help="the FASTA whose size the estimate extrapolates to")
    parser.add_argument("--ncRNA", dest="ncrna", type=Path, default=DATA / "ncRNA.fasta")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    require_backend_cwd()
    check_packages()
    banner(STEP, "estimate the run time")

    return run_cli(["estimate", "--table", need_file(args.table),
                    "--coding_protein", need_file(args.coding), "--ncRNA", need_file(args.ncrna),
                    "--seed", args.seed],
                   title="timing small fits and extrapolating")


if __name__ == "__main__":
    raise SystemExit(main())
