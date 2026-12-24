"""Step 7 — score the external validation set with a trained model, species by species.

This is what produces CRAB's column in the paper's External Validation section (named, not numbered:
its number in the manuscript may move). For each species of the external set it gives, on that
species' own sequences and at the model's own declared cutoff, every metric that section promises —
accuracy, precision, recall, F1, MCC and AUC — together with the four confusion counts the
supplementary table lists, so that table can be refilled from this file and nothing in it has to be
recomputed by hand. The positive class is ncRNA. CPAT's and CPC2's columns are not recomputed here;
they come from those tools and are carried over unchanged.

Two groups of species are reported separately, and the separation is the point of the section: the
ones the model never saw during training, and the ones it did. The gap between the two is the honest
measure of how well the model generalises to a new organism.

Each species is scored on its complete ``cds.all`` plus its ncRNA, so the class balance is the
natural one (roughly 1-7 % ncRNA), not a balanced subset. A metric read at the natural prevalence is
much harsher than one read at 1:1, and it is the number a user of the tool actually meets.

Run it from ``backend/``::

    python -m app.training.s07_validate_external --run app/training/runs/<date>_<time>/full
    python -m app.training.s07_validate_external --model app/models/Bacteria.pkl
"""
import argparse
import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

try:
    from app.training.modules.dataset import FEATURE_COLUMNS, binomial, iter_clean_records, new_parse_stats
    from app.training.s01_audit_external_set import CODING_GLOB, CODING_SUBDIR, NCRNA_GLOB
    from app.training.modules.steps import (DATA, banner, check_packages, require_backend_cwd,
                                            step_dir)
    from app.utils.feature_extraction import extract_3mers
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s07_validate_external\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s07"
EXTERNAL_DIR = DATA / "ncRNA_top1"


def find_model(run_dir: Optional[Path], model_path: Optional[Path]) -> tuple[Path, float]:
    """The model file to score with, and the cutoff its sidecar declares.

    A model is never scored at a guessed cutoff: the sidecar is the model's own, written when it was
    trained, and a model without one is refused instead of being read at 0.5.

    A run that holds several models is a phase 1 run, and there the winner is the one ``results.csv``
    names by training CV F1 — never the first file in ``models/``, which would be ``random_forest``
    by alphabet alone. Steps 13 and 14 pick their model through here too.

    The fitted estimators are not kept in the repository, only the Booster beside them, so a run
    whose ``*.joblib`` have been cleaned away is scored through ``*_booster.pkl`` instead. Both carry
    the same cutoff in their own sidecar, and both score identically.
    """
    from app.utils.model_loader import load_metadata

    from app.training.modules.pipeline import select_winner

    if model_path is None:
        if run_dir is None:
            raise SystemExit("Give --run RUN_DIR (a finished training run) or --model PATH")
        models = sorted((run_dir / "models").glob("*.joblib"))
        if not models:
            boosters = sorted((run_dir / "models").glob("*_booster.pkl"))
            if len(boosters) == 1:
                print(f"   no fitted estimator in {run_dir / 'models'}; scoring its Booster, "
                      f"{boosters[0].name}, which carries the same cutoff")
                return Path(boosters[0]), float(load_metadata(boosters[0])["threshold"])
            raise SystemExit(f"No model in {run_dir / 'models'}: did step 6 finish?")
        if len(models) == 1:
            model_path = models[0]
        else:
            if not (run_dir / "results.csv").is_file():
                raise SystemExit(
                    f"{run_dir / 'models'} holds {len(models)} models and {run_dir} has no "
                    "results.csv to say which one the run chose; name it with --model")
            winner = str(select_winner(run_dir)["model"])
            model_path = run_dir / "models" / f"{winner}.joblib"
            if not model_path.is_file():
                raise SystemExit(f"{run_dir}/results.csv names {winner} as the winner, but "
                                 f"{model_path} is not there")
    meta = load_metadata(model_path)
    return Path(model_path), float(meta["threshold"])


def features_of(path: Path) -> tuple[pd.DataFrame, Dict]:
    """Codon frequencies of every usable sequence in one FASTA, in the table's column order."""
    stats = new_parse_stats()
    rows = [extract_3mers(sequence, FEATURE_COLUMNS)
            for _, sequence in iter_clean_records(path.read_bytes(), stats)]
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS), stats


def score_species(model, threshold: float, ncrna_file: Path, coding_file: Optional[Path]) -> Dict:
    """Metrics of one species: its ncRNA are the positives, its coding sequences the negatives.

    Everything the External Validation section promises is reported, and the four confusion counts
    with it, so the supplementary table can be refilled from this file alone and every rate in it
    can be rederived. The metrics themselves come from ``evaluation.external_metrics``, which step
    12 also calls for CPAT and CPC2: the three columns of that table must differ because the tools
    differ, never because each step spelled a metric its own way.
    """
    from app.training.modules.evaluation import decision_scores, external_metrics

    frames, labels = [], []
    nc, nc_stats = features_of(ncrna_file)
    frames.append(nc)
    labels.append(np.ones(len(nc), dtype=int))
    cd_stats = new_parse_stats()
    if coding_file is not None:
        cd, cd_stats = features_of(coding_file)
        frames.append(cd)
        labels.append(np.zeros(len(cd), dtype=int))

    X = pd.concat(frames, ignore_index=True)
    y = np.concatenate(labels)
    scores = decision_scores(model, X)
    pred = (scores > threshold).astype(int)
    return {
        "n_ncRNA": int((y == 1).sum()), "n_coding": int((y == 0).sum()),
        **external_metrics(y, scores, pred),
        "skipped": nc_stats["skipped_invalid"] + nc_stats["skipped_short"]
                   + cd_stats["skipped_invalid"] + cd_stats["skipped_short"],
    }


def seen_species(run_dir: Optional[Path]) -> set:
    """Species the model was actually TRAINED on in this run — not merely present in its data.

    ``species_counts.csv`` lists every species of the run, train and test alike, so on its own it
    would call a held-out species "seen". The per-species tables are computed on the test split, and
    the split is grouped by species, so a species in one of them is entirely in test: subtracting
    them leaves exactly what the fit saw. Read from the run rather than assumed, because which
    species are held out changes with the seed.
    """
    if run_dir is None:
        return set()
    counts = run_dir / "species_counts.csv"
    if not counts.is_file():
        return set()
    everything = {binomial(label) for label in pd.read_csv(counts)["group"].dropna()}
    # Only sound for a split grouped by species (every run from commit 7562df5 on). On an older run,
    # where strains of one species could sit on both sides, this undercounts what was trained on.
    tested = set()
    for table in run_dir.glob("per_species_*.csv"):
        tested |= {binomial(label) for label in pd.read_csv(table)["group"].dropna()}
    return everything - tested


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=None, help="a finished training run (step 6)")
    parser.add_argument("--model", type=Path, default=None, help="a model file, instead of a run")
    parser.add_argument("--external-dir", type=Path, default=EXTERNAL_DIR)
    parser.add_argument("--out", type=Path, default=None, help="CSV to write (default: <run>/s07_validate_external/)")
    args = parser.parse_args(argv)

    require_backend_cwd()
    check_packages()
    banner(STEP, "score the external validation set")

    from app.utils.model_loader import load_model

    model_path, threshold = find_model(args.run, args.model)
    model = load_model(str(model_path))
    trained_on = seen_species(args.run)
    print(f"   model: {model_path}\n   cutoff: {threshold:.6f} (its own sidecar)")
    print(f"   species this run trained on: {len(trained_on) or 'unknown'} "
          f"(the rest of its data was held out for the test split)")
    print("   this assumes the run's split was grouped by species, as it is from commit 7562df5 on")

    coding = {p.name.split(".")[0]: p for p in (args.external_dir / CODING_SUBDIR).glob(CODING_GLOB)}
    rows = []
    for ncrna_file in sorted(args.external_dir.glob(NCRNA_GLOB)):
        label = ncrna_file.name.split(".")[0]
        species = binomial(label)
        row = {"species": species, "assembly": label}
        row.update(score_species(model, threshold, ncrna_file, coding.get(label)))
        row["seen_in_training"] = species in trained_on if trained_on else None
        rows.append(row)
        print(f"     {species:34s} F1 {row['f1']:.4f}  MCC {row['mcc']:.4f}  "
              f"acc {row['accuracy']:.4f}  AUC {row['auc']:.4f}  "
              f"({row['n_ncRNA']} ncRNA / {row['n_coding']} coding)")

    table = pd.DataFrame(rows)
    out = args.out or ((step_dir(args.run, __file__) / "external_validation.csv") if args.run
                       else Path("external_validation.csv"))
    table.to_csv(out, index=False)
    print(f"\n   wrote {out}")

    if table["seen_in_training"].notna().any():
        print("\n   mean by whether the model had seen the species:")
        print(table.groupby("seen_in_training")[["f1", "mcc"]].agg(["count", "mean"]).to_string())
    print(f"\n   overall mean F1 {table.f1.mean():.4f} | mean MCC {table.mcc.mean():.4f}")
    print("   CPAT and CPC2 keep their published columns; only CRAB's is recomputed here.")
    if args.run:
        (step_dir(args.run, __file__) / "external_validation_meta.json").write_text(json.dumps(
            {"model": str(model_path), "threshold": threshold, "external_dir": str(args.external_dir),
             "species": len(table), "positive_class": "ncRNA"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
