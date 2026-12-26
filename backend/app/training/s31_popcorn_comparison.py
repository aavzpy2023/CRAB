"""Step 31: how does Popcorn score the external set that CRAB, CPAT and CPC2 were scored on?

Popcorn is the one published tool trained only on prokaryotic data for the same coding-versus-
noncoding decision, and the round-1 review asks either for the comparison or for the real reason it
is absent. This step runs it on the identical sequences step 12 gives CPAT and CPC2, so the four
columns differ by the tool and by nothing else.

Three things about the comparison have to be read with the numbers, and the record this step writes
carries all three:

* **No genome is supplied.** With ``-g`` Popcorn derives codon usage and hexamer frequencies from
  the annotation of the genome a sequence comes from, which is information CRAB never receives.
  Scoring on the sequence alone is the comparable setting, and the one Popcorn's own page describes
  for a sequence whose origin is unknown.
* **The classes are not defined identically.** Popcorn was trained on sORFs against sRNAs and
  explicitly excludes housekeeping RNAs (rRNA, tRNA) from its noncoding class; the collection here
  is the whole non-coding complement of Ensembl Bacteria, in which housekeeping RNAs are the bulk.
  Popcorn is therefore being asked about sequences outside the class it was fitted to.
* **The overlap with Popcorn's training data is unknown.** Its paper reports testing on genomes
  whose *genus* was absent from training but does not list the genera, so nothing here establishes
  that our 35 species are unseen for it. ``seen_in_training`` in the output refers to CRAB only.

Popcorn emits a probability that a sequence is **coding**; the positive class of this paper is
ncRNA, so the score is turned round once, here, exactly as step 12 does for the other two tools.

Step 12 must have run first: this step reuses the FASTA it wrote, so that the sequences are the
same file and not merely the same recipe.

Run it from ``backend/``::

    python -m app.training.s31_popcorn_comparison --jobs 48
    python -m app.training.s31_popcorn_comparison --run app/training/runs/<date>_<time>/full
"""
import argparse
import json
import os
from pathlib import Path

import pandas as pd

try:
    from app.training.modules.coding_tools import POPCORN_HOME, check_covered, popcorn_scores
    from app.training.modules.steps import (banner, finished_runs, need_file,
                                            require_backend_cwd, step_dir)
    from app.training.s12_compare_tools_cpc2_cpat import metrics_per_species
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s31_popcorn_comparison\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s31"
TOOL = "Popcorn"

#: Where step 12 leaves the sequences every tool is scored on, and the map back to species.
SEQUENCES = "external_sequences.fasta"
SEQUENCE_MAP = "external_sequences.csv"


def step12_output(run: Path) -> Path:
    """The folder step 12 wrote, which holds the FASTA the other tools were scored on."""
    folder = run / "s12_compare_tools_cpc2_cpat"
    if not (folder / SEQUENCES).is_file():
        raise SystemExit(
            f"{STEP}: {folder / SEQUENCES} is missing. Step 12 writes it, and this step scores\n"
            "    that same file so the tools are compared on identical sequences. Run:\n"
            f"    python -m app.training.s12_compare_tools_cpc2_cpat --run {run}")
    return folder


def seen_species(run: Path) -> dict:
    """Which external species CRAB's training partition contained, from step 7's own table.

    Carried into this step's output so the per-species rows can be read the way Section 3.5 reads
    them. It describes CRAB, never Popcorn, whose training genera are not published.
    """
    table = run / "s07_validate_external" / "external_validation.csv"
    if not table.is_file():
        return {}
    scored = pd.read_csv(table)
    return dict(zip(scored["species"], scored["seen_in_training"]))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, help="run scored by steps 7 and 12 (default: newest full)")
    parser.add_argument("--out", type=Path, help="where to write (default: <run>/s31_popcorn_comparison)")
    parser.add_argument("--popcorn-home", type=Path, default=POPCORN_HOME,
                        help=f"Popcorn's checkout (default: {POPCORN_HOME})")
    parser.add_argument("--python", default="python3", help="the interpreter Popcorn runs under")
    parser.add_argument("--jobs", type=int, default=0,
                        help="parts to score side by side (default: the machine's CPU count)")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, "Popcorn on the external set")

    run = args.run
    if run is None:
        runs = finished_runs("full")
        if not runs:
            raise SystemExit("no finished full run; name one with --run")
        run = runs[0]
    source = step12_output(run)
    fasta = need_file(source / SEQUENCES, "step 12 writes it")
    table = pd.read_csv(need_file(source / SEQUENCE_MAP, "step 12 writes it"))
    jobs = args.jobs or (os.cpu_count() or 1)

    out = args.out or step_dir(run, __file__)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    print(f"   scoring {len(table):,} sequences of {fasta} with {TOOL}, {jobs} at a time")

    answer = popcorn_scores(fasta, work, args.popcorn_home, args.python, jobs)
    check_covered(answer.index, table, TOOL)

    # Popcorn answers "how coding is this?" and labels CODING or NONCODING; the positive class here
    # is ncRNA, so both the score and the call are turned round once, as step 12 does.
    ncrna_score = 1.0 - answer["coding_probability"]
    called_ncrna = (answer["label"].str.upper() == "NONCODING").astype(int)
    rows = metrics_per_species(table, ncrna_score, called_ncrna, TOOL)
    comparison = pd.DataFrame(rows).sort_values("species")
    seen = seen_species(run)
    comparison["crab_seen_in_training"] = comparison["species"].map(seen)

    target = out / "popcorn_comparison.csv"
    comparison.to_csv(target, index=False)
    (out / "popcorn_comparison_meta.json").write_text(json.dumps({
        "run": str(run),
        "sequences": {"fasta": str(fasta), "n": int(len(table)),
                      "from_step": "s12_compare_tools_cpc2_cpat"},
        "tool": {
            "name": TOOL, "home": str(args.popcorn_home), "version": "1.0",
            "model": "DataFiles/model.all.pickle, as distributed",
            "genome": None,
            "genome_note": "run without -g: with a genome Popcorn uses that genome's annotation, "
                           "which CRAB is not given",
            "label_rule": "Popcorn's own CODING/NONCODING call; it documents no adjustable cutoff",
            "jobs": jobs,
        },
        "caveats": {
            "noncoding_class": "Popcorn's noncoding training class is sRNAs and excludes "
                               "housekeeping RNAs; this collection is the whole non-coding "
                               "complement of Ensembl Bacteria",
            "training_overlap": "Popcorn's training genera are not published, so no claim is made "
                                "that these species are unseen for it",
            "seen_in_training": "describes CRAB's training partition only",
        },
    }, indent=2) + "\n", encoding="utf-8")

    print(f"\n   wrote {target}")
    print(comparison[["f1", "mcc", "auc"]].mean().round(4).to_string())
    for seen_value, label in ((True, "seen by CRAB"), (False, "unseen by CRAB")):
        block = comparison[comparison["crab_seen_in_training"] == seen_value]
        if not block.empty:
            print(f"   {label}: {len(block)} species, mean F1 {block['f1'].mean():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
