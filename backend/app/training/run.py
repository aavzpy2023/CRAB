"""The way in: ask what to do and run it. Start here.

This is the only file anyone has to remember. Activate the environment, run it from ``backend/`` and
answer the questions; it does not need arguments, a shell, ``tmux`` or Linux, so it behaves the same
on Windows, macOS and Linux.

    python -m app.training.run

Everything it offers is also a step you can run on its own, and the menu prints the exact command
each time, so after one pass through the menu you know how to run any piece of it directly:

    s01  audit the external validation set against the training data (s01_1 for a remote FASTA)
    s02  declare what is excluded from training (and check what that removes)
    s03  draw the balanced coding sample        (s03_1 estimates the run time)
    s04  search the hyper-parameters
    s05  fit them, set their cutoffs, compare them  (s05_1 names the winner)
    s06  train the winner on the whole dataset
    s07  score the external validation set with a trained model
    s08  build a test FASTA from the species a run never trained on
    s16  draw the taxonomy of the training species
    s17  draw the workflow that built the training data
    s22  draw the protocol as six numbered steps (the methodology figure)
    s19  draw the external validation, species by species (after s07 and s12)
    s20  draw CRAB's F1 on species seen and unseen in training (after s07)
    s21  draw the Rfam validation errors, class by class (after s14)
    s23  describe the cross-validation folds of a finished run
    s24  collect the supplementary tables into one workbook (after s23 and s07)
    s25  measure what the model requires of its input, frame by frame (after s06)
    s26  score the one-line rule baselines on the same three sets
    s27  fit a logistic regression on the same features, under the same protocol (after s05)
    s28  test whether the algorithms differ by more than fold noise (after s23, s27 optional)
    s29.1 resolve the lineage of the external species (before s29)
    s29  spread the error over species instead of folds (after s06, s07; s29.1 optional)
    s30  read the performance by sequence length (after s06)
    s00  all of 2 to 6, then 23, 16, 17, 22, 7, 20, 25, 12, 19, 14.1, 14, 21, 10, 11, 24 and 15,
         order, after one confirmation

The order matters and the menu follows it. What each step needs from the one before is stated in
that step's own file, at the top.
"""
import importlib
from typing import List, Tuple

try:
    from app.training import DEFAULT_SEED
    from app.training.modules.steps import ask, ask_choice, check_packages, confirm, default_jobs, require_backend_cwd
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.run\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

#: (key shown in the menu, what it does, module to import)
MENU: List[Tuple[str, str, str]] = [
    ("1", "audit the external validation set against the training data", "s01_audit_external_set"),
    ("1.1", "the same audit when the big coding FASTA is on another machine", "s01_1_scan_full_cds"),
    ("2", "declare what is excluded from training", "s02_exclude_overlap"),
    ("3", "draw the balanced coding sample", "s03_sample_balanced"),
    ("3.1", "estimate how long training will take", "s03_1_estimate_runtime"),
    ("4", "search the hyper-parameters", "s04_tune_hyperparameters"),
    ("5", "fit the models, set their cutoffs and compare them", "s05_fit_threshold_compare"),
    ("5.1", "name the winning algorithm", "s05_1_select_winner"),
    ("6", "train the winner on the whole dataset (long)", "s06_train_full"),
    ("7", "score the external validation set", "s07_validate_external"),
    ("8", "build a test FASTA from held-out species", "s08_build_heldout"),
    ("9", "count the datasets and write the counts to a text file", "s09_dataset_summary"),
    ("10", "explain the winning model with SHAP", "s10_shap"),
    ("11", "draw the paper's SHAP figures", "s11_shap_figures"),
    ("12", "score the external set with CPAT and CPC2", "s12_compare_tools_cpc2_cpat"),
    ("13", "score Homo sapiens with CRAB, CPAT and CPC2", "s13_transfer_human"),
    ("14", "score the Rfam validation set with CRAB", "s14_validate_rfam"),
    ("14.1", "count the Rfam validation set per RNA category", "s14_1_rfam_benchmark"),
    ("15", "inventory the data and the artefacts of one run", "s15_artifact_inventory"),
    ("16", "draw the taxonomy of the training species", "s16_taxonomy_figure"),
    ("17", "draw the workflow that built the training data", "s17_workflow_figure"),
    ("18", "publish a run: the web's model and the paper's run of record", "s18_publish_run"),
    ("19", "draw the external validation of CRAB, CPC2 and CPAT, species by species", "s19_external_validation_figure"),
    ("20", "draw CRAB's F1 on the external species, seen and unseen in training", "s20_seen_unseen_figure"),
    ("21", "draw the Rfam validation errors, class by class", "s21_rfam_error_figure"),
    ("22", "draw the protocol as six numbered steps (the methodology figure)", "s22_methodology_figure"),
    ("23", "describe the cross-validation folds of a finished run", "s23_fold_composition"),
    ("24", "collect the supplementary tables into one workbook", "s24_supplementary_tables"),
    ("25", "measure what the model requires of its input", "s25_frame_robustness"),
    ("26", "score the one-line rule baselines", "s26_baselines"),
    ("27", "fit the logistic-regression baseline", "s27_logistic_baseline"),
    ("28", "test the algorithm comparison for significance", "s28_algorithm_test"),
    ("29.1", "resolve the lineage of the external species", "s29_1_external_taxonomy"),
    ("29", "spread the error over species, not folds", "s29_species_dispersion"),
    ("30", "read the performance by sequence length", "s30_length_performance"),
    ("0", "run steps 2 to 6 in order, then the figures, the external validation and the inventory", "s00_run_all"),
]


def ask_arguments(module: str) -> List[str]:
    """Ask only what that step genuinely needs; everything else keeps its declared default."""
    argv: List[str] = []
    if module in ("s04_tune_hyperparameters", "s06_train_full", "s05_fit_threshold_compare", "s00_run_all"):
        argv += ["--n-jobs", ask("Threads to use", str(default_jobs()))]
    if module in ("s04_tune_hyperparameters", "s06_train_full", "s03_sample_balanced", "s00_run_all"):
        argv += ["--seed", ask("Seed (the paper's is the default; changing it changes the data)",
                               str(DEFAULT_SEED))]
    if module == "s01_audit_external_set":
        argv += [ask("Folder of the external set", "app/training/datasets/ncRNA_top1"),
                 "--train-ncrna", ask("Training ncRNA FASTA", "app/training/datasets/ncRNA.fasta"),
                 "--train-coding", ask("Training coding FASTA (the FULL one)",
                                       "app/training/datasets/cRNA_full.fasta")]
    if module == "s02_exclude_overlap" and confirm("Count what the exclusions remove? (reads the FASTA)", "no"):
        argv += ["--check"]
    if module == "s00_run_all":
        from app.training.s00_run_all import CHAIN
        steps = tuple(number for number, _, _ in CHAIN)
        argv += ["--until", ask_choice("Last step to run", steps[-1], steps)]
    if module == "s01_1_scan_full_cds":
        argv += ["--external-dir", ask("Folder of the external set", "app/training/datasets/ncRNA_top1"),
                 "--coding", ask("Path to the COMPLETE coding FASTA", "app/training/datasets/cRNA_full.fasta"),
                 "--report", ask("Write the report to", "app/training/datasets/external_audit/full_cds_matches.txt")]
    if module == "s07_validate_external":
        argv += ["--run", ask("Run folder of the trained model", "")]
    if module == "s26_baselines":
        run_dir = ask("Run folder to write the tables beside (empty for none)", "")
        argv += ["--run", run_dir] if run_dir else []
        sets = ask("Sets to measure, comma separated (empty for balanced, external, human)", "")
        argv += ["--only", sets] if sets else []
    if module == "s27_logistic_baseline":
        run_dir = ask("Balanced phase to match (empty for the newest)", "")
        argv += ["--run", run_dir] if run_dir else []
    if module == "s28_algorithm_test":
        run_dir = ask("Balanced phase to test (empty for the newest)", "")
        argv += ["--run", run_dir] if run_dir else []
    if module == "s29_1_external_taxonomy":
        dump = ask("Folder with NCBI's rankedlineage.dmp (empty to ask NCBI instead)", "")
        argv += ["--taxdump", dump] if dump else ["--online"]
    if module == "s29_species_dispersion":
        run_dir = ask("Full phase to describe (empty for the newest)", "")
        argv += ["--run", run_dir] if run_dir else []
        table = ask("Training table, or its label and group columns (empty for the recorded one)", "")
        argv += ["--table", table] if table else []
    if module == "s30_length_performance":
        run_dir = ask("Full phase to describe (empty for the newest)", "")
        argv += ["--run", run_dir] if run_dir else []
        if confirm("Read the FASTA again? (slow; otherwise the cached lengths are used)", "no"):
            argv += ["--rebuild"]
    if module == "s25_frame_robustness":
        argv += ["--run", ask("Run folder of the trained model", "")]
        families = ask("Families to measure, comma separated "
                       "(empty for all: offset, flank, window, strand)", "")
        argv += ["--only", families] if families else []
    if module == "s08_build_heldout":
        argv += ["--run", ask("Run folder whose held-out species to draw from", ""),
                 "--coding", ask("Coding FASTA to draw from",
                                 "app/training/datasets/cRNA_full.fasta"),
                 "--n-per-class", ask("Records per class in the small file", "60")]
    if module == "s09_dataset_summary":
        argv += ["--coding", ask("Coding FASTA to count", "app/training/datasets/cRNA_full.fasta")]
    if module == "s10_shap":
        argv += ["--run", ask("Run folder whose winning model to explain", "")]
        sample = ask("Rows to explain (empty for all; a full-data run needs a sample)", "")
        if sample:
            argv += ["--sample", sample]
    if module == "s11_shap_figures":
        from app.training.s11_shap_figures import DEFAULT_PALETTE, PALETTES
        argv += ["--run", ask("Run folder whose SHAP values to draw", ""),
                 "--venue", ask("Journal, for the column width (default is 85 mm)", "default"),
                 "--palette", ask_choice("Colour scale ('all' draws one set per palette to compare)",
                                         DEFAULT_PALETTE, (*sorted(PALETTES), "all"))]
    if module == "s16_taxonomy_figure":
        run = ask("Run folder whose species to draw (empty for the newest full run)", "")
        dump = ask("Folder with NCBI's new_taxdump (empty to reuse the lineages already saved)", "")
        argv += (["--run", run] if run else []) + (["--taxdump", dump] if dump else [])
    if module == "s17_workflow_figure":
        run = ask("Launch folder holding full/ and balanced_fit/ (empty for the newest)", "")
        argv += ["--run", run] if run else []
    if module == "s19_external_validation_figure":
        run = ask("Run folder scored by steps 7 and 12 (empty for the newest full run)", "")
        argv += ["--run", run] if run else []
    if module == "s20_seen_unseen_figure":
        run = ask("Run folder scored by step 7 (empty for the newest full run)", "")
        argv += ["--run", run] if run else []
    if module == "s21_rfam_error_figure":
        run = ask("Run folder scored by step 14 (empty for the newest full run)", "")
        argv += ["--run", run] if run else []
    if module == "s23_fold_composition":
        run = ask("Phase folder whose folds to describe, full/ or balanced_fit/ "
                  "(empty for the newest full run)", "")
        argv += ["--run", run] if run else []
    if module in ("s15_artifact_inventory", "s24_supplementary_tables"):
        what = "inventory" if module == "s15_artifact_inventory" else "collect the tables of"
        run = ask(f"Launch folder to {what} (empty for the published run)", "")
        argv += ["--run", run] if run else []
    if module == "s18_publish_run":
        run = ask("Launch folder to publish (empty for the newest finished one)", "")
        argv += ["--run", run] if run else []
    if module == "s12_compare_tools_cpc2_cpat":
        from app.training.s12_compare_tools_cpc2_cpat import TOOLS
        argv += ["--run", ask("Run folder to write the comparison beside", "")]
        tool = ask_choice("Tool to run ('both' is the paper's table)", "both", ("both", *TOOLS))
        if tool != "both":
            argv += ["--only", tool]
    if module == "s13_transfer_human":
        from app.training.s13_transfer_human import TOOLS as HUMAN_TOOLS
        argv += ["--ncrna", ask("Homo_sapiens.GRCh38.ncrna.fa (decompressed)", ""),
                 "--coding", ask("Homo_sapiens.GRCh38.cds.all.fa (decompressed)", ""),
                 "--run", ask("Run folder whose model scores the CRAB column", "")]
        tool = ask_choice("Tool to run ('all' is the paper's table)", "all",
                          ("all", *HUMAN_TOOLS))
        if tool != "all":
            argv += ["--only", tool]
    return argv


def main(argv=None) -> int:
    require_backend_cwd()
    check_packages()
    print("\n=== CRAB training ===")
    print("    Answer with the number of a step. Enter keeps the value in brackets.\n")
    for key, label, module in MENU:
        print(f"    {key:>3}  {label}")
        print(f"         python -m app.training.{module}")

    keys = [key for key, _, _ in MENU]
    choice = ask_choice("\nWhich step?", "0", keys)
    module = next(m for k, _, m in MENU if k == choice)

    step_argv = ask_arguments(module)
    printable = f"python -m app.training.{module} {' '.join(step_argv)}".strip()
    print(f"\n    about to run:\n      {printable}")
    if not confirm("Start now?"):
        print("    Cancelled. The command above runs it directly whenever you want.")
        return 0

    step = importlib.import_module(f"app.training.{module}")
    return step.main(step_argv)


if __name__ == "__main__":
    raise SystemExit(main())
