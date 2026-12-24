"""Step 14 — CRAB on the Rfam validation set, before and after removing what resembles training.

This produces the Rfam validation section's own numbers. The set is ncRNA only, so there is no
negative class and the single quantity it can report is the fraction recovered as ncRNA, that is
sensitivity: precision, specificity, F1, MCC and AUC are undefined here and must not appear beside
it. The co-author's text reports exactly that fraction, so this step reports the same thing with the
model the paper now deploys.

Three groupings, because the section makes a claim about each:

* **The whole set, and the set minus the sequences BLASTN placed at 90 % identity and 80 % query
  coverage of a training sequence.** If sensitivity holds up on the second, similarity to training
  was not carrying the first.
* **Per RNA category**, which is what the section's per-category claims need and never had. Step
  14.1 counts the categories; this step adds what CRAB did with each.
* **By whether Infernal found the sequence's Rfam family among the training ncRNA.** Families the
  model never met are the stricter test, and the section quotes a figure for each group.

The model is not re-fitted and its threshold is not re-estimated here: a cutoff derived on bacterial
out-of-fold predictions is applied unchanged, as it is everywhere else in the paper. Sequences pass
through ``iter_clean_records``, the same filter the training pipeline applies, and whatever it drops
is reported rather than quietly removed from the denominator — Rfam sequences carry IUPAC ambiguity
codes that bacterial reference FASTA mostly do not.

Usage:
    python -m app.training.s14_validate_rfam --run app/training/runs/<date>_<time>/full
    python -m app.training.s14_validate_rfam --model PATH --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

import pandas as pd

try:
    from app.training.modules.dataset import (FEATURE_COLUMNS, iter_clean_records, new_parse_stats)
    from app.training.modules.evaluation import decision_scores
    from app.training.modules.steps import banner, need_file, step_dir
    from app.training.s07_validate_external import find_model
    from app.training.s14_1_rfam_benchmark import BENCHMARK_DIR, RFAM_DIR, digest, read_regions
    from app.utils.feature_extraction import extract_3mers
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s14_validate_rfam\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s14"

FASTA = BENCHMARK_DIR / "Rfam_bacteria1_80.fa"
RETAINED = BENCHMARK_DIR / "Rfam_sin_similitud90.fa"
REGIONS = BENCHMARK_DIR / "regiones_bacteria_benchmark.tsv"
FAMILIES_IN_TRAINING = BENCHMARK_DIR / "resultados_independencia" / "familias_entrenamiento.csv"

# Only for a bare --model, which belongs to no run; with --run the output goes to <run>/s14.
OUT_DIR = Path("app/training/runs/rfam")

WHOLE_SET = "benchmark"
WITHOUT_SIMILAR = "without_training_similarity"


def read_fasta(path: Path) -> Tuple[Dict[str, str], Dict]:
    """Identifier to sequence, through the filter the training pipeline uses, with its tally."""
    stats = new_parse_stats()
    sequences = {name: sequence for name, sequence in iter_clean_records(path.read_bytes(), stats)}
    return sequences, stats


def crab_scores(sequences: Dict[str, str], model_path: Path, batch: int = 50_000) -> pd.Series:
    """P(ncRNA) per identifier, in batches because the feature matrix is 64 columns wide."""
    import joblib

    model = joblib.load(model_path)
    names = list(sequences)
    pieces = []
    for start in range(0, len(names), batch):
        chunk = names[start:start + batch]
        frame = pd.DataFrame([extract_3mers(sequences[name], FEATURE_COLUMNS) for name in chunk],
                             columns=FEATURE_COLUMNS)
        pieces.append(pd.Series(decision_scores(model, frame), index=chunk, dtype=float))
    return pd.concat(pieces) if pieces else pd.Series(dtype=float)


def annotate(scores: pd.Series, table: pd.DataFrame, trained_families: Set[str]) -> pd.DataFrame:
    """One row per scored sequence: its category, its family, and whether training met that family."""
    by_id = table.set_index("esl_id")
    unknown = sorted(set(scores.index) - set(by_id.index))
    if unknown:
        raise SystemExit(
            f"{STEP}: {len(unknown)} scored sequence(s) have no row in the region table, so their "
            f"RNA category is unknown; the first is {unknown[0]}.\n"
            "    That table is the only record of which families and categories went into the set.")
    frame = pd.DataFrame({"ncrna_score": scores})
    frame["rna_class"] = by_id.loc[frame.index, "RNA_class"].to_numpy()
    frame["rfam_acc"] = by_id.loc[frame.index, "rfam_acc"].to_numpy()
    frame["family_in_training"] = frame["rfam_acc"].isin(trained_families)
    return frame


def sensitivity_rows(frame: pd.DataFrame, threshold: float, sequence_set: str) -> List[Dict]:
    """Every grouping the section quotes, as rows of one table."""
    called = frame["ncrna_score"] > threshold

    def row(grouping: str, group: str, mask) -> Dict:
        n = int(mask.sum())
        hits = int(called[mask].sum())
        return {"sequence_set": sequence_set, "grouping": grouping, "group": group,
                "n": n, "predicted_ncRNA": hits, "predicted_coding": n - hits,
                "sensitivity": round(hits / n, 6) if n else None}

    rows = [row("all", "all", pd.Series(True, index=frame.index))]
    for rna_class in sorted(frame["rna_class"].unique()):
        rows.append(row("rna_class", rna_class, frame["rna_class"] == rna_class))
    for flag, name in ((True, "detected_in_training"), (False, "not_detected_in_training")):
        rows.append(row("family_in_training", name, frame["family_in_training"] == flag))
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=None,
                        help="a finished training run; its model's sidecar carries the cutoff")
    parser.add_argument("--model", type=Path, default=None,
                        help="a model file to score with (its .json sidecar must sit beside it)")
    parser.add_argument("--fasta", type=Path, default=FASTA)
    parser.add_argument("--retained", type=Path, default=RETAINED)
    parser.add_argument("--regions", type=Path, default=REGIONS)
    parser.add_argument("--families-in-training", type=Path, default=FAMILIES_IN_TRAINING)
    parser.add_argument("--out", type=Path, default=None,
                        help=f"default: {OUT_DIR}/<run or model name>")
    args = parser.parse_args(argv)

    banner(STEP, "CRAB on the Rfam validation set")
    for path in (args.fasta, args.retained, args.regions, args.families_in_training):
        need_file(path, f"the Rfam artefacts live in {RFAM_DIR}")

    model_path, threshold = find_model(args.run, args.model)
    out_dir = args.out or (step_dir(args.run, __file__) if args.run else OUT_DIR / model_path.stem)
    out_dir.mkdir(parents=True, exist_ok=True)

    table = read_regions(args.regions)
    trained = set(pd.read_csv(args.families_in_training)["rfam_acc"])

    print(f"   model: {model_path.name} at its own cutoff {threshold:.6f}, "
          "derived on bacterial out-of-fold predictions and not re-estimated here")

    sequences, stats = read_fasta(args.fasta)
    retained_ids = set(read_fasta(args.retained)[0])
    stray = sorted(retained_ids - set(sequences))
    if stray:
        raise SystemExit(f"{STEP}: {len(stray)} sequence(s) of {args.retained} are not in "
                         f"{args.fasta}; the two files are not the same set before and after the "
                         "exclusion.")

    scores = crab_scores(sequences, model_path)
    frame = annotate(scores, table, trained)
    frame["in_set_without_similar"] = frame.index.isin(retained_ids)
    frame["predicted_ncRNA"] = frame["ncrna_score"] > threshold

    rows = sensitivity_rows(frame, threshold, WHOLE_SET)
    rows += sensitivity_rows(frame[frame["in_set_without_similar"]], threshold, WITHOUT_SIMILAR)
    result = pd.DataFrame(rows)

    result_path = out_dir / "rfam_validation.csv"
    result.to_csv(result_path, index=False)
    scored_path = out_dir / "rfam_scored_sequences.csv"
    frame.to_csv(scored_path, index_label="esl_id")

    meta = {
        "step": STEP,
        "model": str(model_path),
        "cutoff": threshold,
        "cutoff_origin": "bacterial out-of-fold, unchanged",
        "metric": "sensitivity only; the set has no coding class, so precision, specificity, F1, "
                  "MCC and AUC are not defined on it",
        "sequences_scored": len(sequences),
        "sequences_without_similarity": len(retained_ids),
        "filter": {"kept": stats["kept"], "skipped_invalid": stats["skipped_invalid"],
                   "skipped_short": stats["skipped_short"],
                   "offending_chars": sorted(stats["offending_chars"])},
        "families_detected_in_training": len(trained),
        "sources": {},
    }
    for name, path in (("fasta", args.fasta), ("retained", args.retained),
                       ("regions", args.regions), ("families", args.families_in_training),
                       ("model", model_path)):
        meta["sources"][name] = {"file": str(path), "bytes": path.stat().st_size,
                                 "sha256": digest(path)}
    (out_dir / "rfam_validation_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print()
    print(result.to_string(index=False))
    print(f"\n{STEP}: {result_path}")
    print(f"{STEP}: {scored_path}")
    dropped = stats["skipped_invalid"] + stats["skipped_short"]
    if dropped:
        print(f"{STEP}: the shared filter dropped {dropped} of the set's sequences "
              f"({stats['skipped_invalid']} with characters outside ACGTUN, "
              f"{stats['skipped_short']} too short), so the section's denominator is "
              f"{len(sequences)} and not the count before filtering.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
