"""Step 26 — what a one-line rule achieves on the same sets, so the model is read against it.

The paper's contribution is that the algorithm was chosen by comparison rather than by assumption,
and the comparison it makes is between three learners. A reviewer asks the question one level down:
what does any learner add over reading the annotation structure directly? Both classes come from
genome annotations, so a coding record is in frame, has a length that is a multiple of three and
carries no internal stop codon, while a non-coding record usually breaks at least one of those.
A rule can say so in one line.

This step measures those rules on the three sets the manuscript reports — the balanced bacterial
collection, the external species and the human records — so that every claim about what CRAB
achieves can be read beside what costs nothing. Three rules:

- **internal stop**: non-coding if any codon but the last is TAA, TAG or TGA.
- **frame or stop**: non-coding if the length is not a multiple of three, or the above.
- **length**: non-coding if shorter than a cut point, which is *learned on the balanced bacterial
  set* and then applied unchanged to the other two. It is in the table to be refuted, not to be
  quoted: it is what a reader assumes a trinucleotide model might be doing, and it transfers badly.

**The prevalence trap, which decides whether the table is honest.** The balanced set is 1:1 and the
external set is about 1:141. An F1 read at one prevalence may not be set beside an F1 read at the
other, and the rules look far better at 1:1 than they are. Every row therefore carries its own ``n``
and its own positive rate, and the external rows carry the per-species mean the manuscript quotes,
which is the only figure comparable with Section 3.5.

Nothing here is fitted except the length cut, and that one is reported with the set it was fitted on.

Run it from ``backend/``::

    python -m app.training.s26_baselines --run app/training/runs/<date>_<time>/full
    python -m app.training.s26_baselines --run RUN --only external
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from app.training import DEFAULT_SEED
    from app.training.modules.dataset import (assembly_from_header, is_excluded, iter_clean_records,
                                              new_parse_stats, read_exclusions)
    from app.training.modules.steps import DATA, banner, check_packages, require_backend_cwd, step_dir
    from app.training.s01_audit_external_set import CODING_GLOB, CODING_SUBDIR, NCRNA_GLOB
    from app.training.s07_validate_external import EXTERNAL_DIR
    from app.training.s25_frame_robustness import read_external
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s26_baselines\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s26"
STOP_CODONS = ("TAA", "TAG", "TGA")
HUMAN_NCRNA = DATA / "Homo_sapiens.GRCh38.ncrna.fa"
HUMAN_CODING = DATA / "Homo_sapiens.GRCh38.cds.all.fa"
SETS = ("balanced", "external", "human")

#: Percentile grid the length cut is searched over, as the verifier searched it.
CUT_GRID = np.arange(1, 99, 0.25)


def structure(sequence: str) -> Tuple[int, bool, bool]:
    """``(length, length is not a multiple of three, an internal codon is a stop)``.

    "Internal" excludes the last codon, because a true coding record ends in a stop: counting it
    would call every CDS non-coding and the rule would be a different rule. Codons are read from the
    first base, which is the frame the features are read in as well.
    """
    sequence = sequence.upper().replace("U", "T")
    codons = len(sequence) // 3
    stops = [sequence[i:i + 3] in STOP_CODONS for i in range(0, 3 * codons, 3)]
    return len(sequence), len(sequence) % 3 != 0, any(stops[:-1])


def structure_table(sequences: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame([structure(s) for s in sequences],
                        columns=["length", "frame_broken", "internal_stop"])


def read_balanced(ncrna: Path, coding: Path, exclude_file: Optional[Path]) -> pd.DataFrame:
    """The balanced collection the algorithm comparison was run on, through the training cleaner.

    The same two files and the same exclusion step 12 retrains CPAT on, so a rule measured here is
    measured on the collection the manuscript's comparison used. Species are taken from the ncRNA
    headers only, and the coding sample's are not resolved, because nothing below groups this set.
    """
    excluded = frozenset(read_exclusions(exclude_file)) if exclude_file else frozenset()
    rows = []
    for source, is_ncrna in ((ncrna, 1), (coding, 0)):
        stats = new_parse_stats()
        for header, sequence in iter_clean_records(source.read_bytes(), stats):
            if is_excluded(assembly_from_header(header), excluded):
                continue
            rows.append((is_ncrna, sequence))
    return pd.DataFrame(rows, columns=["y", "seq"])


def read_human(ncrna: Path, coding: Path) -> pd.DataFrame:
    """The human records of Section 3.6, read through the same cleaner as everything else."""
    rows = []
    for source, is_ncrna in ((ncrna, 1), (coding, 0)):
        stats = new_parse_stats()
        for _, sequence in iter_clean_records(source.read_bytes(), stats):
            rows.append((is_ncrna, sequence))
    return pd.DataFrame(rows, columns=["y", "seq"])


def best_length_cut(length: np.ndarray, y: np.ndarray) -> float:
    """The length cut that maximises F1 on the set given, searched over a percentile grid.

    Fitted on one set and then applied unchanged to the others, which is the point: a cut chosen on
    bacteria is what a reader imagines a length-aware model would use, and the table exists to show
    how far that travels.
    """
    from sklearn.metrics import f1_score

    best_score, best_cut = -1.0, float(np.median(length))
    for cut in np.unique(np.percentile(length, CUT_GRID)):
        score = f1_score(y, (length <= cut).astype(int), zero_division=0)
        if score > best_score:
            best_score, best_cut = score, float(cut)
    return best_cut


def rules_of(table: pd.DataFrame, cut: float) -> Dict[str, np.ndarray]:
    """Each rule's call on one set: 1 means non-coding, the manuscript's positive class."""
    return {
        "any internal in-frame stop": table["internal_stop"].to_numpy().astype(int),
        "length not a multiple of three, or an internal in-frame stop":
            (table["frame_broken"] | table["internal_stop"]).to_numpy().astype(int),
        f"length <= {cut:.0f} nt (cut fitted on the balanced bacterial set)":
            (table["length"] <= cut).to_numpy().astype(int),
    }


def measure_rule(name: str, which_set: str, y: np.ndarray, pred: np.ndarray,
                 species: Optional[np.ndarray]) -> Tuple[Dict, List[Dict]]:
    """One row of the table, and the per-species rows behind it when the set has species.

    Through ``external_metrics``, the function steps 7, 12 and 25 report through, so a rule's F1 and
    the model's F1 are the same quantity. A rule emits a call and no score, so ``auc`` is undefined
    and is reported as the call's own AUC only where that is meaningful — it is not, so the column
    is left out and the comparison rests on F1 and MCC, which is what Tables 1 to 3 print anyway.
    """
    from app.training.modules.evaluation import external_metrics

    pooled = external_metrics(y, pred.astype(float), pred)
    per_species: List[Dict] = []
    if species is not None:
        for name_of_species in np.unique(species):
            mask = species == name_of_species
            if y[mask].min() == y[mask].max():
                continue
            row = {"set": which_set, "rule": name, "species": name_of_species,
                   "n": int(mask.sum())}
            row.update(external_metrics(y[mask], pred[mask].astype(float), pred[mask]))
            per_species.append(row)

    frame = pd.DataFrame(per_species)
    summary = {
        "set": which_set,
        "rule": name,
        "n": int(len(y)),
        "ncrna_rate_pct": 100.0 * float((y == 1).mean()),
        "f1_pooled": pooled["f1"],
        "mcc_pooled": pooled["mcc"],
        "precision": pooled["precision"],
        "recall_ncrna": pooled["recall_ncRNA"],
        "cds_called_ncrna_pct": 100.0 * (1.0 - pooled["recall_coding"]),
        "f1_mean_species": float(frame["f1"].mean()) if len(frame) else float("nan"),
        "mcc_mean_species": float(frame["mcc"].mean()) if len(frame) else float("nan"),
        "species_measured": int(len(frame)),
    }
    return summary, per_species


def properties(table: pd.DataFrame, y: np.ndarray) -> Dict:
    """What the rules rest on, class by class: the annotation artefact itself, in percentages.

    Reported beside the rules because a rule's score is only interesting once it is clear what the
    data made easy. These are the figures the Discussion's CDS-artefact limitation quotes.
    """
    out = {}
    for label, name in ((0, "coding"), (1, "ncrna")):
        mask = y == label
        if not mask.any():
            continue
        out[f"{name}_frame_broken_pct"] = 100.0 * float(table.loc[mask, "frame_broken"].mean())
        out[f"{name}_internal_stop_pct"] = 100.0 * float(table.loc[mask, "internal_stop"].mean())
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, default=None,
                        help="a finished training run, to write the tables beside its others")
    parser.add_argument("--only", default=None,
                        help=f"comma-separated sets to measure (of {', '.join(SETS)})")
    parser.add_argument("--external-dir", type=Path, default=EXTERNAL_DIR)
    parser.add_argument("--ncrna", type=Path, default=DATA / "ncRNA.fasta")
    parser.add_argument("--coding", type=Path, default=DATA / f"cRNA_sample_seed{DEFAULT_SEED}.fasta")
    parser.add_argument("--exclude-file", type=Path, default=DATA / "excluded_assemblies.txt")
    parser.add_argument("--human-ncrna", type=Path, default=HUMAN_NCRNA)
    parser.add_argument("--human-coding", type=Path, default=HUMAN_CODING)
    parser.add_argument("--out", type=Path, default=None,
                        help="CSV to write (default: <run>/s26_baselines/)")
    args = parser.parse_args(argv)

    require_backend_cwd()
    check_packages()
    banner(STEP, "what a one-line rule achieves on the same sets")

    wanted = SETS if not args.only else tuple(s.strip() for s in args.only.split(","))
    unknown = [s for s in wanted if s not in SETS]
    if unknown:
        raise SystemExit(f"{STEP}: no such set: {unknown}. They are {', '.join(SETS)}.")

    collections: Dict[str, Tuple[pd.DataFrame, Optional[np.ndarray]]] = {}
    if "balanced" in wanted:
        table = read_balanced(args.ncrna, args.coding, args.exclude_file)
        collections["balanced"] = (table, None)
    if "external" in wanted:
        table = read_external(args.external_dir)
        collections["external"] = (table[["y", "seq"]], table["species"].to_numpy())
    if "human" in wanted:
        table = read_human(args.human_ncrna, args.human_coding)
        collections["human"] = (table, None)

    structures, labels = {}, {}
    for name, (table, _) in collections.items():
        structures[name] = structure_table(table["seq"].tolist())
        labels[name] = table["y"].to_numpy()
        print(f"   {name}: {len(table):,} sequences, "
              f"{int(labels[name].sum()):,} ncRNA / {int((labels[name] == 0).sum()):,} coding")

    # The cut is fitted on the balanced set wherever it is available, so that the other sets are
    # scored with a cut they did not choose — which is the only way the length row means anything.
    if "balanced" in structures:
        cut = best_length_cut(structures["balanced"]["length"].to_numpy(), labels["balanced"])
        cut_from = "balanced"
    else:
        first = wanted[0]
        cut = best_length_cut(structures[first]["length"].to_numpy(), labels[first])
        cut_from = first
        print(f"   WARNING: the balanced set was not measured, so the length cut is fitted on "
              f"{first} and the length row is in-sample there")
    print(f"   length cut: {cut:.0f} nt, fitted on the {cut_from} set\n")

    summaries, per_species, measured_properties = [], [], {}
    for name, (table, species) in collections.items():
        y = labels[name]
        measured_properties[name] = properties(structures[name], y)
        for rule, pred in rules_of(structures[name], cut).items():
            summary, rows = measure_rule(rule, name, y, pred, species)
            summaries.append(summary)
            per_species.extend(rows)
            mean_f1 = summary["f1_mean_species"]
            spread = f"  per-species F1 {mean_f1:.4f}" if mean_f1 == mean_f1 else ""
            print(f"     {name:9s} {rule:62s} F1 {summary['f1_pooled']:.4f}  "
                  f"MCC {summary['mcc_pooled']:.4f}{spread}")

    out_dir = step_dir(args.run, __file__) if args.run else Path(".")
    out = args.out or (out_dir / "baselines.csv")
    pd.DataFrame(summaries).to_csv(out, index=False)
    if per_species:
        pd.DataFrame(per_species).to_csv(out.with_name("baselines_per_species.csv"), index=False)
    out.with_name("baselines_meta.json").write_text(json.dumps({
        "sets": {name: int(len(labels[name])) for name in collections},
        "length_cut_nt": cut,
        "length_cut_fitted_on": cut_from,
        "stop_codons": list(STOP_CODONS),
        "internal_excludes_last_codon": True,
        "positive_class": "ncRNA",
        "annotation_properties_pct": measured_properties,
        "fitted": "the length cut only",
    }, indent=2))
    print(f"\n   wrote {out}")
    print("   F1 at 1:1 is not comparable with F1 at the external prevalence; every row carries "
          "its own n and ncRNA rate")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
