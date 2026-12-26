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

Step 12 should have run first: this step reuses the FASTA it wrote, so that the sequences are the
same file and not merely the same recipe. Step 12 keeps that file in working space, which a
finished run does not always hold, so when it is gone the file is built again with step 12's own
code and the record says which of the two happened.

Run it from ``backend/``::

    python -m app.training.s31_popcorn_comparison --jobs 48
    python -m app.training.s31_popcorn_comparison --run app/training/runs/<date>_<time>/full
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from app.training.modules.coding_tools import (POPCORN_HOME, check_covered, popcorn_model,
                                                   popcorn_scores)
    from app.training.modules.steps import (banner, finished_runs, require_backend_cwd, step_dir)
    from app.training.s12_compare_tools_cpc2_cpat import (EXTERNAL_DIR, external_sequences,
                                                           metrics_per_species)
    from sklearn.metrics import f1_score, precision_recall_curve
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
CEILING = "popcorn_threshold_ceiling.csv"
SEQUENCES = "external_sequences.fasta"
SEQUENCE_MAP = "external_sequences.csv"


def shared_sequences(run: Path, external_dir: Path, work: Path):
    """The FASTA every tool is scored on: step 12's own, or the same file built again.

    Step 12 writes it under its ``tools/`` working folder, which a finished run does not always
    keep — the run of record does not. Rebuilding calls step 12's ``external_sequences``, so the
    records, the filter that admits them and the identifiers are the ones CPAT and CPC2 answered
    about whichever branch is taken; what differs is only whether the bytes are reused or remade.

    Returns the FASTA, the map back to species, and where it came from, which goes in the record.
    """
    for folder in (run / "s12_compare_tools_cpc2_cpat" / "tools",
                   run / "s12_compare_tools_cpc2_cpat"):
        if (folder / SEQUENCES).is_file() and (folder / SEQUENCE_MAP).is_file():
            return folder / SEQUENCES, pd.read_csv(folder / SEQUENCE_MAP), str(folder)
    if not external_dir.is_dir():
        raise SystemExit(
            f"{STEP}: step 12 left no {SEQUENCES} under {run / 's12_compare_tools_cpc2_cpat'},\n"
            f"    and it cannot be rebuilt because {external_dir} is not there either.\n"
            "    Point --external-dir at the external species, or run step 12 first.")
    print(f"   step 12 kept no {SEQUENCES}; rebuilding it from {external_dir}")
    fasta, table = external_sequences(external_dir, work)
    return fasta, table, "rebuilt from the external species, step 12's own code"


def threshold_ceiling(table: pd.DataFrame, ncrna_score: pd.Series, pred: pd.Series) -> pd.DataFrame:
    """How well Popcorn could do if its cutoff were chosen on these very data, per species.

    Popcorn exposes no cutoff: the label in its output is the model's own call, set by its authors
    for their domain. Its AUC on this set is close to CRAB's while its F1 is not, so a reviewer may
    reasonably ask how much of that gap is the cutoff rather than the ranking. This answers it by
    giving Popcorn the best threshold the data allow, **separately for each species and chosen on
    the same sequences it is scored on**.

    The result is therefore an optimistic ceiling and **not comparable with any other column of the
    paper**: CRAB's cutoff came from internal cross-validation, never from the external set, and
    CPAT's from out-of-fold predictions. It bounds the cutoff's contribution; it does not measure
    a tool.
    """
    rows = []
    for species, block in table.groupby("species"):
        y = (block["true_class"] == "ncRNA").to_numpy().astype(int)
        scores = ncrna_score.loc[block["id"]].to_numpy()
        own = f1_score(y, pred.loc[block["id"]].to_numpy().astype(int), zero_division=0)
        precision, recall, cuts = precision_recall_curve(y, scores)
        f1 = np.divide(2 * precision * recall, precision + recall,
                       out=np.zeros_like(precision), where=(precision + recall) > 0)
        best = int(f1.argmax())
        rows.append({"species": species, "n_ncRNA": int(y.sum()), "n_coding": int((y == 0).sum()),
                     "f1_own_cutoff": own,
                     "best_threshold": float(cuts[min(best, len(cuts) - 1)]),
                     "f1_at_best_threshold": float(f1[best])})
    return pd.DataFrame(rows).sort_values("species")


def model_record(popcorn_home: Path) -> dict:
    """Which of Popcorn's two pickles answered, by name and digest.

    It ships each one twice, identical in content but written under different scikit-learn versions
    (``DataFiles/README.txt``), so the name alone does not identify what ran.
    """
    model, stats = popcorn_model(popcorn_home)
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (model, stats)}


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
    parser.add_argument("--external-dir", type=Path, default=EXTERNAL_DIR,
                        help=f"the external species, only read if step 12 kept no FASTA "
                             f"(default: {EXTERNAL_DIR})")
    parser.add_argument("--popcorn-home", type=Path, default=POPCORN_HOME,
                        help=f"Popcorn's checkout (default: {POPCORN_HOME})")
    # Popcorn is run from its own directory, where a version manager such as pyenv can resolve a
    # bare "python3" to another interpreter than this one: on the laptop that one's scikit-learn is
    # incomplete and the model will not unpickle. This process's interpreter has what Popcorn needs.
    parser.add_argument("--python", default=sys.executable,
                        help="the interpreter Popcorn runs under (default: this one)")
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
    jobs = args.jobs or (os.cpu_count() or 1)
    out = args.out or step_dir(run, __file__)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    fasta, table, came_from = shared_sequences(run, args.external_dir, work)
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

    ceiling = threshold_ceiling(table, ncrna_score, called_ncrna)
    ceiling.to_csv(out / CEILING, index=False)
    print(f"   cutoff ceiling: mean F1 {ceiling['f1_at_best_threshold'].mean():.4f} at the best "
          f"per-species threshold, against {ceiling['f1_own_cutoff'].mean():.4f} as distributed")
    (out / "popcorn_comparison_meta.json").write_text(json.dumps({
        "run": str(run),
        "sequences": {"fasta": str(fasta), "n": int(len(table)),
                      "from_step": "s12_compare_tools_cpc2_cpat", "source": came_from},
        "tool": {
            "name": TOOL, "home": str(args.popcorn_home), "version": "1.0",
            "model": model_record(args.popcorn_home),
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
