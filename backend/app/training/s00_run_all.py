"""Step 0 — run the whole protocol of the paper, in order, after one confirmation.

This is the one command that reproduces the experiment end to end:

    2. declare what is excluded from training   (s02_exclude_overlap)
    3. draw the balanced coding sample           (s03_sample_balanced)
    4. search the hyper-parameters               (s04_tune_hyperparameters)
    5. fit them, set their cutoffs, compare them (s05_fit_threshold_compare)
    6. train the winner on the whole dataset     (s06_train_full)
   23. describe its cross-validation folds       (s23_fold_composition)
   16. draw the taxonomy figure of that run      (s16_taxonomy_figure)
   17. draw the workflow figure of that run      (s17_workflow_figure)
   22. draw the methodology figure               (s22_methodology_figure)
    7. score the external set with that model    (s07_validate_external)
   20. draw its F1, seen and unseen species      (s20_seen_unseen_figure)
   25. measure what it requires of its input      (s25_frame_robustness)
   12. score it with CPAT and CPC2               (s12_compare_tools_cpc2_cpat)
   19. draw the external validation figure       (s19_external_validation_figure)
 14.1. count the Rfam validation set             (s14_1_rfam_benchmark)
   14. score the Rfam set with that model        (s14_validate_rfam)
   21. draw its errors, class by class           (s21_rfam_error_figure)
   10. explain that model with SHAP              (s10_shap)
   11. draw the SHAP figures                     (s11_shap_figures)
   24. collect the supplementary tables          (s24_supplementary_tables)
   15. inventory the data and the run            (s15_artifact_inventory)

The figures come after the training so that they always show the data of the run just made. They take
seconds and each can be redrawn on its own at any time, from the menu or by its own command.

Steps 10 and 11 come last, before the inventory only, because SHAP on the full-data model takes hours
while everything before it takes minutes: ``--until 21`` gives the whole protocol without them (user
decision, 2026-12-24). The Rfam steps join the chain for the same reason the figures did — the
section's sensitivities must come out of the run that produced the model they describe — and 14.1
precedes 14 because it is what says how many sequences each category holds.

Step 12 runs CPAT, R and CPC2, which are not Python dependencies of this project. They are looked
for by themselves (``coding_tools.find_cpat`` and ``find_cpc2``; ``--cpat-home``, ``--cpc2-home`` and
``--cpc2-python`` name another place) before anything starts, like the complete coding FASTA step 6 needs and the external set, because
finding one missing after hours of training would be too late. ``--dry-run`` lists what is missing,
and ``--until 20`` runs everything that comes before CPAT and CPC2.

Step 1, the audit of the external set, is deliberately not here: it is what decides the content of
step 2, so a person reads its report and then edits the exclusions.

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
from importlib.util import find_spec
from pathlib import Path
from typing import Optional

try:
    from app.training import DEFAULT_SEED
    from app.training.modules.steps import (
        DATA, RUNS, banner, check_packages, confirm, default_jobs, launch_dir, publication_notice,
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
    ("4", "search the hyper-parameters", "s04_tune_hyperparameters"),
    ("5", "fit the models, set their cutoffs and compare them", "s05_fit_threshold_compare"),
    ("6", "train the winner on everything", "s06_train_full"),
    ("23", "describe its cross-validation folds", "s23_fold_composition"),
    ("16", "draw the taxonomy figure", "s16_taxonomy_figure"),
    ("17", "draw the workflow figure", "s17_workflow_figure"),
    ("22", "draw the methodology figure", "s22_methodology_figure"),
    ("7", "score the external set with that model", "s07_validate_external"),
    ("20", "draw its F1, seen and unseen species", "s20_seen_unseen_figure"),
    ("25", "measure what it requires of its input", "s25_frame_robustness"),
    ("12", "score it with CPAT and CPC2", "s12_compare_tools_cpc2_cpat"),
    ("19", "draw the external validation figure", "s19_external_validation_figure"),
    ("14.1", "count the Rfam validation set", "s14_1_rfam_benchmark"),
    ("14", "score the Rfam set with that model", "s14_validate_rfam"),
    ("21", "draw its errors, class by class", "s21_rfam_error_figure"),
    ("10", "explain that model with SHAP", "s10_shap"),
    ("11", "draw the SHAP figures", "s11_shap_figures"),
    ("24", "collect the supplementary tables", "s24_supplementary_tables"),
    ("15", "inventory the data and the run", "s15_artifact_inventory"),
)

#: (number, label, module) of the manuscript's own steps, in the order they must run.
#:
#: These are not part of producing the model and are deliberately outside ``CHAIN``: step 26 needs
#: two human FASTA files from Ensembl that the training chain never asks for, and 27 and 28 serve
#: the paper's comparison rather than the released classifier. They are grouped here all the same,
#: because the Data Availability Statement promises the script behind every table: without one
#: command for them, Table 2, Table 1's fourth column and the test of Section 3.2 are reproducible
#: only by someone who already knows which step makes which.
PAPER = (
    ("26", "score the one-line rule baselines", "s26_baselines"),
    ("27", "fit the logistic-regression baseline", "s27_logistic_baseline"),
    ("28", "test the algorithm comparison for significance", "s28_algorithm_test"),
    ("29", "spread the error over species, not folds", "s29_species_dispersion"),
    ("30", "read the performance by sequence length", "s30_length_performance"),
)

#: Steps given the balanced phase of a launch rather than the launch itself.
BALANCED_PHASE = ("s27_logistic_baseline", "s28_algorithm_test")

#: Steps that work inside the trained model's own phase folder instead of the launch that holds it.
READ_FULL = ("s23_fold_composition", "s16_taxonomy_figure", "s07_validate_external", "s12_compare_tools_cpc2_cpat",
             "s19_external_validation_figure", "s20_seen_unseen_figure", "s25_frame_robustness",
             "s14_1_rfam_benchmark", "s14_validate_rfam", "s21_rfam_error_figure",
             "s10_shap", "s11_shap_figures", "s26_baselines", "s29_species_dispersion",
             "s30_length_performance")

#: Steps that draw, and so need matplotlib; 10 and 11 need ``shap`` as well.
PLOTTING = ("s16_taxonomy_figure", "s17_workflow_figure", "s22_methodology_figure",
            "s19_external_validation_figure", "s20_seen_unseen_figure", "s21_rfam_error_figure",
            "s11_shap_figures")

#: The width the manuscript is written at, drawn beside the journal's own.
#:
#: The journal takes 180 mm, a page of the manuscript 165.1 mm, and the figure has to be laid out at
#: the size it is printed at, not scaled afterwards. Drawing only the journal's width left the
#: figures the text actually uses outside the chain, to be drawn by hand step by step: the run then
#: did not hold what the paper was built from, which is the whole point of having a run of record.
MANUSCRIPT_VENUE = "gdocs"

#: What steps 14.1 and 14 read, under ``DATA``; a test ties this list to the steps' own constants.
RFAM_INPUTS = (
    "rfam/benchmark/regiones_bacteria_benchmark.tsv",
    "rfam/benchmark/Rfam_bacteria1_80.fa",
    "rfam/benchmark/secuencias_excluidas90.txt",
    "rfam/benchmark/Rfam_sin_similitud90.fa",
    "rfam/benchmark/resultados_independencia/familias_entrenamiento.csv",
)


def newest_launch() -> Optional[Path]:
    """The launch folder of the most recent finished run, or ``None``.

    A launch holds its phases, so the newest finished ``balanced_fit`` names it; ``--paper`` needs
    that phase in particular, since steps 27 and 28 read it.
    """
    from app.training.modules.steps import finished_runs

    phases = finished_runs("balanced_fit")
    return phases[0].parent if phases else None


def unmet_needs(modules: list, tools: dict) -> list:
    """What the planned steps need from outside the chain and this machine does not have.

    ``tools`` is what step 12 will be given, so what is checked here is what runs hours later.
    """
    from app.training.modules.coding_tools import missing_tools
    from app.training.s10_shap import INSTALL_HINT

    needs = []
    planned = set(modules)
    whole = DATA / "cRNA_full.fasta"
    if "s06_train_full" in modules and not whole.is_file():
        needs.append(f"step 6: every coding sequence, in {whole}")
    external = DATA / "ncRNA_top1"
    if {"s07_validate_external", "s12_compare_tools_cpc2_cpat"} & planned and not external.is_dir():
        needs.append(f"steps 7 and 12: the external validation set, in {external}")
    if "s12_compare_tools_cpc2_cpat" in modules:
        needs += [f"step 12: {tool}" for tool in missing_tools(**tools)]
    if {"s14_1_rfam_benchmark", "s14_validate_rfam"} & planned:
        rfam = DATA / "rfam"
        if not rfam.is_dir():
            needs.append(f"steps 14.1 and 14: the co-author's Rfam set, in {rfam}")
        else:
            needs += [f"steps 14.1 and 14: {DATA / name}" for name in RFAM_INPUTS
                      if not (DATA / name).is_file()]
    if set(PLOTTING) & planned and not find_spec("matplotlib"):
        needs.append(f"the figure steps: matplotlib ({INSTALL_HINT})")
    if {"s10_shap", "s11_shap_figures"} & planned and not find_spec("shap"):
        needs.append(f"steps 10 and 11: shap ({INSTALL_HINT})")
    if "s26_baselines" in modules:
        needs += [f"step 26: the human collection, in {path}"
                  for path in (DATA / "Homo_sapiens.GRCh38.ncrna.fa", DATA / "Homo_sapiens.GRCh38.cds.all.fa")
                  if not path.is_file()]
    if "s29_species_dispersion" in modules:
        # It needs two of the training table's columns, in the training table's order; the complete
        # table is 5 GB and a machine that only checks the paper's numbers need not hold it.
        labels = DATA / "table_full_labels.csv.gz"
        if not (DATA / "table_full.csv").is_file() and not labels.is_file():
            needs.append(f"step 29: the training table, or its label and group columns in {labels} "
                         "(see the step's own docstring)")
        if not (DATA / "external_taxonomy.csv").is_file():
            needs.append("step 29: the lineages of the external species, from "
                         "s29_1_external_taxonomy (without them it reports no phylum)")
    if "s30_length_performance" in modules:
        # Either the lengths it cached once, or the two FASTA to read them from again: the table
        # itself holds frequencies, and a frequency does not give a length back.
        cache = DATA / "table_full_lengths.csv.gz"
        if not cache.is_file():
            needs += [f"step 30: {path}, to measure the lengths (or the cache in {cache})"
                      for path in (DATA / "ncRNA.fasta", DATA / "cRNA_full.fasta") if not path.is_file()]
    if "s24_supplementary_tables" in modules and not find_spec("openpyxl"):
        from app.training.s24_supplementary_tables import INSTALL_HINT as PAPER_HINT

        needs.append(f"step 24: openpyxl ({PAPER_HINT})")
    return needs


def step_argv(module: str, seed: int, jobs: int, launch: Path, tools: Optional[dict] = None,
              venue: Optional[str] = None) -> list:
    """The arguments each step takes; the steps that only read data take none.

    Every training phase is told the same launch folder, so one chain leaves one dated folder
    holding ``balanced_tune/``, ``balanced_fit/`` and ``full/`` instead of three stamped siblings.

    ``venue`` is for the second pass over a drawing step; the figure lands in a subfolder named for
    it, so the two widths do not overwrite each other.
    """
    if venue:
        return step_argv(module, seed, jobs, launch, tools) + ["--venue", venue]
    if module in ("s04_tune_hyperparameters", "s06_train_full"):
        return ["--seed", str(seed), "--n-jobs", str(jobs), "--run", str(launch)]
    if module == "s03_sample_balanced":
        return ["--seed", str(seed)]
    if module == "s05_fit_threshold_compare":
        return ["--n-jobs", str(jobs), "--run", str(launch)]
    if module in READ_FULL:
        argv = ["--run", str(launch / "full")]
        if module in ("s29_species_dispersion", "s30_length_performance") and not (DATA / "table_full.csv").is_file():
            # the columns it needs, when the 5 GB table is elsewhere; the lengths cache carries them too
            for labels in (DATA / "table_full_lengths.csv.gz", DATA / "table_full_labels.csv.gz"):
                if labels.is_file():
                    argv += ["--table", str(labels)]
                    break
        if module == "s12_compare_tools_cpc2_cpat":
            for name, value in (tools or {}).items():
                argv += ["--" + name.replace("_", "-"), str(value)]
        return argv
    if module in BALANCED_PHASE:
        return ["--run", str(launch / "balanced_fit")]
    if module in ("s17_workflow_figure", "s22_methodology_figure", "s24_supplementary_tables",
                  "s15_artifact_inventory"):
        return ["--run", str(launch)]
    return []


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--until", default=None, choices=[n for n, _, _ in (*CHAIN, *PAPER)],
                        help="last step to run (default: all of the group being run)")
    parser.add_argument("--paper", action="store_true",
                        help="run the manuscript's steps (26 to 30) over a finished run, "
                             "instead of the training chain; needs --run")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-jobs", type=int, default=None)
    parser.add_argument("--run", type=Path, default=None,
                        help="the launch folder for all of it (default: a new runs/<date>_<time>)")
    parser.add_argument("--cpat-home", type=Path, help="folder of CPAT's programs (default: found by itself)")
    parser.add_argument("--cpc2-home", type=Path, help="folder of CPC2's release (default: found by itself)")
    parser.add_argument("--cpc2-python", type=Path,
                        help="interpreter for CPC2, with biopython and six (default: the one beside CPAT)")
    parser.add_argument("--dry-run", action="store_true", help="print the chain and start nothing")
    parser.add_argument("--yes", action="store_true",
                        help="answer the confirmation in advance, for an unattended launch")
    args = parser.parse_args(argv)

    require_backend_cwd()
    check_packages()
    banner(STEP, "the paper's protocol, end to end")

    group = PAPER if args.paper else CHAIN
    numbers = [n for n, _, _ in group]
    until = args.until or numbers[-1]
    if until not in numbers:
        raise SystemExit(f"   step {until} is not in the {'paper' if args.paper else 'training'} "
                         f"group; it holds {', '.join(numbers)}.")

    jobs = args.n_jobs or default_jobs()
    # Stamped once here, not inside each phase, and the folder itself is only made once something is
    # actually going to run, so --dry-run leaves nothing behind. A caller that must know the folder
    # before the chain starts — a script that scores the trained model afterwards — names it with
    # --run instead of reading it back out of this output.
    # The paper's steps read a run that already exists; the training chain makes one.
    if args.paper:
        target = args.run or newest_launch()
        if target is None:
            raise SystemExit("   --paper reads a finished run and there is none here; name it with --run.")
    else:
        target = args.run or RUNS / stamp()
    planned = group[:numbers.index(until) + 1]
    print(f"   seed {args.seed} | {jobs} threads")
    print(f"   {'reading the run under' if args.paper else 'everything of this launch goes under'} {target}/")
    for number, label, module in planned:
        print(f"     {number}. {label}  (python -m app.training.{module})")
    from app.training.modules.coding_tools import CPAT_HOME, CPC2_HOME

    # Absolute, because CPC2 runs from its own folder; not resolved, because the ``python`` of a
    # virtual environment is a link, and following it leaves the environment.
    cpat_home = (args.cpat_home or CPAT_HOME).expanduser().absolute()
    tools = {"cpat_home": cpat_home, "cpc2_home": (args.cpc2_home or CPC2_HOME).expanduser().absolute(),
             "cpc2_python": str((args.cpc2_python or cpat_home / "python").expanduser().absolute())}
    if any(module == "s12_compare_tools_cpc2_cpat" for _, _, module in planned):
        print(f"   CPAT from {tools['cpat_home']}\n   CPC2 from {tools['cpc2_home']}")
    needs = unmet_needs([module for _, _, module in planned], tools)
    if needs:
        print("\n   This machine lacks:\n" + "\n".join(f"     - {need}" for need in needs))
    if args.dry_run:
        print("\n   (dry run: nothing started)")
        return 0

    if not args.yes and not sys.stdin.isatty():
        raise SystemExit(
            "   Nothing started: there is no terminal to ask, and this chain takes hours.\n"
            "   Add --yes to run it unattended (tmux, nohup, a script)."
        )
    if needs:
        raise SystemExit("   Nothing started: the chain would stop at " + needs[0].partition(":")[0]
                         + ", hours from now, for want of what is listed above.\n"
                           "   --until ends the chain before the step that needs it.")
    if not args.yes:
        last = planned[-1]
        cost = "minutes" if args.paper else "hours; step 6 alone takes hours"
        if not confirm(f"\n   Start it? {len(planned)} steps, ending at step {last[0]} "
                       f"({last[1]}); it takes {cost}", "no"):
            print("   Nothing started.")
            return 0

    import importlib

    launch = target if args.paper else (launch_dir(target.name) if target.parent == RUNS else target)
    launch.mkdir(parents=True, exist_ok=True)
    for number, label, module in planned:
        step = importlib.import_module(f"app.training.{module}")
        for venue in (None, MANUSCRIPT_VENUE) if module in PLOTTING else (None,):
            code = step.main(step_argv(module, args.seed, jobs, launch, tools, venue))
            if code != 0:
                where = f" at the {venue} width" if venue else ""
                print(f"\n   STOPPED at step {number} ({label}){where}: it returned {code}. "
                      f"Nothing after it was run.")
                return code
    if args.paper:
        print(f"\n   the manuscript's steps finished. Results in {launch}/")
        return 0
    print(f"\n   the whole chain finished. Results in {launch}/")
    print(publication_notice(launch))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
