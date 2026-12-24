"""Step 0 — run the whole protocol of the paper, in order, after one confirmation.

This is the one command that reproduces the experiment end to end:

    2. declare what is excluded from training   (s02_exclude_overlap)
    3. draw the balanced coding sample           (s03_sample_balanced)
    4. search the hyper-parameters               (s04_tune)
    5. fit the three models and compare them     (s05_fit_compare)
    6. train the winner on the whole dataset     (s06_train_full)
   16. draw the taxonomy figure of that run      (s16_taxonomy_figure)
   17. draw the workflow figure of that run      (s17_workflow_figure)
   15. inventory the data and the run            (s15_artifact_inventory)

The figures close the chain so that they always show the data of the run just made. They take seconds
and each can be redrawn on its own at any time, from the menu or by its own command.

Step 1, the audit of the external set, is deliberately not here: it is what decides the content of
step 2, so a person reads its report and then edits the exclusions. Step 7 is not here either, since
it needs a model and belongs after the training.

Each step stops the chain if it fails, so step 6 can never start from a step 5 that did not finish.
Phase 2 is long: on a laptop, hours. Use ``--until 5`` to stop after the model comparison, which is
what phase 1 of the paper needs, and leave phase 2 for a machine that can take it.

Because of that cost, the chain prints what it is about to do and asks before starting any of it.
The question is the only guard: the bare command is short, easy to reach for while exploring, and it
would otherwise occupy the machine for hours and write a new run folder. ``--yes`` answers it in
advance, which is what an unattended launch needs; with no terminal to ask, nothing starts.

Run it from ``backend/``::

    python -m app.training.s00_run_all
    python -m app.training.s00_run_all --until 5      # stop before the full-data training
    python -m app.training.s00_run_all --dry-run
    python -m app.training.s00_run_all --yes          # unattended: tmux, nohup, a script
"""
import argparse
import sys
from pathlib import Path

try:
    from app.training import DEFAULT_SEED
    from app.training.modules.steps import (
        RUNS, banner, check_packages, confirm, default_jobs, launch_dir, publication_notice,
        require_backend_cwd, stamp,
    )
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s00_run_all\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s00"

#: (number, label, module) in the order they must run.
CHAIN = (
    ("2", "declare the exclusions", "s02_exclude_overlap"),
    ("3", "draw the balanced sample", "s03_sample_balanced"),
    ("4", "search the hyper-parameters", "s04_tune"),
    ("5", "fit and compare the models", "s05_fit_compare"),
    ("6", "train the winner on everything", "s06_train_full"),
    ("16", "draw the taxonomy figure", "s16_taxonomy_figure"),
    ("17", "draw the workflow figure", "s17_workflow_figure"),
    ("15", "inventory the data and the run", "s15_artifact_inventory"),
)


def step_argv(module: str, seed: int, jobs: int, launch: Path) -> list:
    """The arguments each step takes; the steps that only read data take none.

    Every training phase is told the same launch folder, so one chain leaves one dated folder
    holding ``balanced_tune/``, ``balanced_fit/`` and ``full/`` instead of three stamped siblings.
    """
    if module in ("s04_tune", "s06_train_full"):
        return ["--seed", str(seed), "--n-jobs", str(jobs), "--run", str(launch)]
    if module == "s03_sample_balanced":
        return ["--seed", str(seed)]
    if module == "s05_fit_compare":
        return ["--n-jobs", str(jobs), "--run", str(launch)]
    if module == "s16_taxonomy_figure":
        return ["--run", str(launch / "full")]
    if module in ("s17_workflow_figure", "s15_artifact_inventory"):
        return ["--run", str(launch)]
    return []


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--until", default=CHAIN[-1][0], choices=[n for n, _, _ in CHAIN],
                        help="last step to run (default: all of them)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--run", type=Path, default=None,
                        help="the launch folder for all of it (default: a new runs/<date>_<time>)")
    parser.add_argument("--dry-run", action="store_true", help="print the chain and start nothing")
    parser.add_argument("--yes", action="store_true",
                        help="answer the confirmation in advance, for an unattended launch")
    args = parser.parse_args(argv)

    require_backend_cwd()
    check_packages()
    banner(STEP, "the paper's protocol, end to end")

    jobs = args.n_jobs or default_jobs()
    # Stamped once here, not inside each phase, and the folder itself is only made once something is
    # actually going to run, so --dry-run leaves nothing behind. A caller that must know the folder
    # before the chain starts — a script that scores the trained model afterwards — names it with
    # --run instead of reading it back out of this output.
    target = args.run or RUNS / stamp()
    planned = CHAIN[:[n for n, _, _ in CHAIN].index(args.until) + 1]
    print(f"   seed {args.seed} | {jobs} threads")
    print(f"   everything of this launch goes under {target}/")
    for number, label, module in planned:
        print(f"     {number}. {label}  (python -m app.training.{module})")
    if args.dry_run:
        print("\n   (dry run: nothing started)")
        return 0

    if not args.yes:
        if not sys.stdin.isatty():
            raise SystemExit(
                "   Nothing started: there is no terminal to ask, and this chain takes hours.\n"
                "   Add --yes to run it unattended (tmux, nohup, a script)."
            )
        last = planned[-1]
        if not confirm(f"\n   Start it? {len(planned)} steps, ending at step {last[0]} "
                       f"({last[1]}); step 6 alone takes hours", "no"):
            print("   Nothing started.")
            return 0

    import importlib

    launch = launch_dir(target.name) if target.parent == RUNS else target
    launch.mkdir(parents=True, exist_ok=True)
    for number, label, module in planned:
        step = importlib.import_module(f"app.training.{module}")
        code = step.main(step_argv(module, args.seed, jobs, launch))
        if code != 0:
            print(f"\n   STOPPED at step {number} ({label}): it returned {code}. "
                  f"Nothing after it was run.")
            return code
    print(f"\n   the whole chain finished. Results in {launch}/")
    print(publication_notice(launch))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
