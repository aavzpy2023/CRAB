"""Step 29 — how the error is spread over species, not over folds.

Section 3.3 argues that the model's behaviour does not depend on the biological partition from the
standard deviation of five folds. A fold holds about 138 species and 685,000 sequences, so its
aggregate hides every species inside it: a fold whose F1 is 0.958 can contain a species the model
never gets right. This step reports the quantity the claim is about — one recall and one
false-positive rate per species — and refits nothing.

**Where the numbers come from.** Inside cross-validation, from the out-of-fold probabilities the
training saved under ``oof/``: each sequence is scored by the fold's own model, which never saw it,
and the run's own cutoff turns the probability into a call. On the held-out partition, from the
``per_species_<model>.csv`` the training already wrote. Both tables are built by
``per_species_metrics``, the same function, so the two partitions are directly comparable.

**What a species contributes.** One row, whatever its size. That is the point: pooled metrics are
dominated by the largest species, and 860 species span 1 to 153,621 sequences. Precision and F1
need both classes present in quantity and are left empty below ``min_species_n`` of either (the
run's own value, as the held-out table uses); recall of each class is reported for every species
that has that class at all. The false-positive rate is ``1 - recall_coding``: the share of a
species' coding sequences called ncRNA.

**The external set.** Its per-species table already exists; what this step adds is the phylum of
each species and whether that phylum appears in training at all. Training covers eight phyla, and
839 of its 860 species sit in three of them, so an external species from an unrepresented phylum is
testing extrapolation, not generalisation, and should be read as such.

No taxonomy is resolved here: the training lineages come from ``s16_taxonomy_figure --taxdump``
and the external ones from ``s29_1_external_taxonomy``. When a table is absent the step still
reports both partitions and says so instead of failing.

Run it from ``backend/``::

    python -m app.training.s29_species_dispersion
    python -m app.training.s29_species_dispersion --run app/training/runs/<date>_<time>/full

The table it needs is only two of the training table's columns, so a machine that does not hold the
complete table can pass the labels alone::

    ssh <host> 'cut -d, -f66,67 .../table_full.csv | gzip -1' > app/training/datasets/table_full_labels.csv.gz
    python -m app.training.s29_species_dispersion --table app/training/datasets/table_full_labels.csv.gz

Either way the rebuilt split is checked against the fold class counts the training recorded and
against the labels saved beside the probabilities, so a table in the wrong order is refused.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from app.training.modules.evaluation import per_species_metrics
    from app.training.modules.steps import (banner, finished_runs, need_file, require_backend_cwd,
                                            step_dir)
    from app.training.s23_fold_composition import (check_against_training, fold_rows, load_labels,
                                                   read_config, read_cutoffs)
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    raise SystemExit(
        "s29: run it from backend/ as a module: python -m app.training.s29_species_dispersion"
    ) from exc

STEP = "s29"

#: Default model: the one the paper distributes.
MODEL = "xgboost"

#: Recall below this is reported as a species the model largely misses.
POOR_RECALL = 0.8

#: False-positive rate above this is reported as a species whose coding sequences are called ncRNA.
HIGH_FPR = 0.01

#: Where the lineages live: the training species, written by ``s16_taxonomy_figure --taxdump``,
#: and the external ones, written by ``s29_1_external_taxonomy``.
TAXONOMY = Path("app/training/datasets/species_taxonomy.csv")
EXTERNAL_TAXONOMY = Path("app/training/datasets/external_taxonomy.csv")


def oof_calls(run: Path, model: str, y_train, cutoffs: dict):
    """The out-of-fold call for every sequence of the training partition, at the run's cutoff.

    Refuses probabilities that were not saved for this partition, in this order: a mismatch means
    the table is not the one the run was trained on and every per-species row would be wrong.
    """
    import numpy as np

    path = need_file(run / "oof" / f"{model}.npz", "a finished training phase writes it")
    if model not in cutoffs:
        raise SystemExit(f"{STEP}: {run}/results.csv gives no cutoff for {model}")
    saved = np.load(path)
    scores, labels = saved["scores"], saved["y"]
    if len(labels) != len(y_train):
        raise SystemExit(f"{STEP}: {path} holds {len(labels)} labels and this training partition "
                         f"has {len(y_train)}; name the right table with --table")
    if not np.array_equal(labels, y_train):
        raise SystemExit(f"{STEP}: the labels in {path} are not those of this training partition, in "
                         "this order, so its probabilities cannot be matched to these species")
    return (scores > cutoffs[model]).astype(int), float(cutoffs[model])


def with_fpr(frame):
    """The table as the paper reads it: a false-positive rate beside the recall of each class."""
    frame = frame.rename(columns={"group": "species"}).copy()
    frame["fpr_coding"] = 1.0 - frame["recall_coding"]
    return frame


def add_phylum(frame, *tables: Path):
    """The phylum of each species, left empty where no table names it.

    Several tables because the training species and the external ones are resolved separately:
    ``species_taxonomy.csv`` covers the 860 the model was fitted on, ``external_taxonomy.csv`` the
    35 it was tested on. The first table that names a species wins.
    """
    import pandas as pd

    present = [path for path in tables if path and Path(path).is_file()]
    if not present:
        frame["phylum"] = pd.NA
        return frame, 0
    lineage = pd.concat([pd.read_csv(path, usecols=["species", "phylum"]) for path in present],
                        ignore_index=True).drop_duplicates(subset="species", keep="first")
    merged = frame.merge(lineage, on="species", how="left")
    return merged, int(merged["phylum"].notna().sum())


def spread(frame, label: str) -> dict:
    """What the fold-level standard deviations cannot show: the spread over species."""
    recall = frame["recall_ncRNA"].dropna()
    fpr = frame["fpr_coding"].dropna()
    return {
        "partition": label,
        "species": int(len(frame)),
        "species_with_ncRNA": int(len(recall)),
        "recall_ncRNA": {
            "min": float(recall.min()), "p10": float(recall.quantile(0.10)),
            "median": float(recall.median()), "p90": float(recall.quantile(0.90)),
            "max": float(recall.max()),
            f"below_{POOR_RECALL}": int((recall < POOR_RECALL).sum()),
            "zero": int((recall == 0).sum()),
        },
        "fpr_coding": {
            "min": float(fpr.min()), "median": float(fpr.median()),
            "p90": float(fpr.quantile(0.90)), "max": float(fpr.max()),
            f"above_{HIGH_FPR}": int((fpr > HIGH_FPR).sum()),
        },
    }


def by_phylum(frame):
    """Per-phylum medians, largest phylum first; the claim M9 attacks is about this level."""
    known = frame[frame["phylum"].notna()]
    if known.empty:
        return None
    rows = []
    for phylum, part in known.groupby("phylum"):
        recall = part["recall_ncRNA"].dropna()
        fpr = part["fpr_coding"].dropna()
        rows.append({
            "phylum": phylum,
            "n_species": int(len(part)),
            "median_recall_ncRNA": float(recall.median()) if len(recall) else float("nan"),
            "min_recall_ncRNA": float(recall.min()) if len(recall) else float("nan"),
            "median_fpr_coding": float(fpr.median()) if len(fpr) else float("nan"),
            "max_fpr_coding": float(fpr.max()) if len(fpr) else float("nan"),
        })
    import pandas as pd

    return pd.DataFrame(rows).sort_values("n_species", ascending=False).reset_index(drop=True)


def external_table(run: Path, trained_phyla: set, *taxonomies: Path):
    """The external species with their phylum and whether training holds that phylum at all."""
    import pandas as pd

    path = run / "s07_validate_external" / "external_validation.csv"
    if not path.is_file():
        return None
    frame = pd.read_csv(path)
    frame["fpr_coding"] = 1.0 - frame["recall_coding"]
    frame, resolved = add_phylum(frame, *taxonomies)
    frame["phylum_in_training"] = frame["phylum"].map(
        lambda value: pd.NA if pd.isna(value) else value in trained_phyla)
    columns = ["species", "phylum", "phylum_in_training", "seen_in_training", "n_ncRNA", "n_coding",
               "recall_ncRNA", "fpr_coding", "f1", "auc"]
    return frame[columns].sort_values("f1").reset_index(drop=True), resolved


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, help="training phase to describe (default: the newest full one)")
    parser.add_argument("--table", type=Path,
                        help="training table, or just its label and group columns "
                             "(default: the one the run recorded)")
    parser.add_argument("--model", default=MODEL, help=f"model to read out-of-fold (default: {MODEL})")
    parser.add_argument("--taxonomy", type=Path, default=TAXONOMY, help="lineages of the training species")
    parser.add_argument("--external-taxonomy", type=Path, default=EXTERNAL_TAXONOMY,
                        help="lineages of the external species (s29_1_external_taxonomy writes it)")
    parser.add_argument("--out", type=Path, help="where to write (default: <run>/s29_species_dispersion)")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, "per-species recall and false-positive rate")

    import pandas as pd

    run = args.run
    if run is None:
        runs = finished_runs("full")
        if not runs:
            raise SystemExit("no finished full run; name one with --run")
        run = runs[0]
    config = read_config(run)
    min_n = int(config.get("min_species_n", 10))

    table = args.table or Path(config.get("cli_args", {}).get("table", ""))
    if not table or not Path(table).is_file():
        raise SystemExit(f"{STEP}: {run} was trained on {table or 'a table it did not record'}, which is "
                         "not here; name it with --table, or its label and group columns alone")
    table = need_file(Path(table))

    y, groups = load_labels(table)
    rows, splits, train_idx, test_idx = fold_rows(y, groups, config)
    check_against_training(rows, config)  # the rebuilt split is the one the model was trained on
    cutoffs = read_cutoffs(run)
    y_train, g_train = y[train_idx], groups[train_idx]
    pred, cutoff = oof_calls(run, args.model, y_train, cutoffs)

    cv = with_fpr(per_species_metrics(y_train, pred, g_train, min_n))
    cv, resolved_cv = add_phylum(cv, args.taxonomy)
    cv.insert(0, "partition", "cross_validation")

    held = None
    held_path = run / f"per_species_{args.model}.csv"
    if held_path.is_file():
        held, _ = add_phylum(with_fpr(pd.read_csv(held_path)), args.taxonomy)
        held.insert(0, "partition", "held_out")

    trained_phyla = set(cv["phylum"].dropna())
    external = external_table(run, trained_phyla, args.taxonomy, args.external_taxonomy)

    out = args.out or step_dir(run, __file__)
    out.mkdir(parents=True, exist_ok=True)
    species = pd.concat([frame for frame in (cv, held) if frame is not None], ignore_index=True)
    species_path = out / "species_dispersion.csv"
    species.to_csv(species_path, index=False)

    summaries = [spread(cv, "cross_validation")]
    if held is not None:
        summaries.append(spread(held, "held_out"))
    phyla = by_phylum(cv)
    phyla_path = out / "phylum_summary.csv"
    if phyla is not None:
        phyla.to_csv(phyla_path, index=False)
    external_path = out / "external_species.csv"
    if external is not None:
        external[0].to_csv(external_path, index=False)

    meta = {
        "step": STEP,
        "run": str(run),
        "model": args.model,
        "threshold": cutoff,
        "min_species_n": min_n,
        "table": {"file": str(table), "bytes": table.stat().st_size},
        "taxonomy": {"training": str(args.taxonomy), "external": str(args.external_taxonomy),
                     "resolved_species": resolved_cv, "of": int(len(cv))},
        "phyla_in_training": sorted(trained_phyla),
        "agrees_with_cv_fold_class_counts": True,
        "spread": summaries,
        "external_species_resolved": None if external is None else external[1],
    }
    meta_path = out / "species_dispersion_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    for summary in summaries:
        recall, fpr = summary["recall_ncRNA"], summary["fpr_coding"]
        print(f"\n   {summary['partition']}: {summary['species']} species, "
              f"{summary['species_with_ncRNA']} of them with ncRNA")
        print(f"     recall of ncRNA   median {recall['median']:.4f}, "
              f"p10 {recall['p10']:.4f}, min {recall['min']:.4f}; "
              f"{recall[f'below_{POOR_RECALL}']} species below {POOR_RECALL}, {recall['zero']} at zero")
        print(f"     false positives   median {fpr['median']:.6f}, p90 {fpr['p90']:.6f}, "
              f"max {fpr['max']:.6f}; {fpr[f'above_{HIGH_FPR}']} species above {HIGH_FPR:.0%}")
    if phyla is not None:
        print("\n   inside cross-validation, by phylum:")
        print(phyla.to_string(index=False))
    else:
        print(f"\n   {args.taxonomy} does not name a phylum for these species, so there is no "
              "per-phylum reading; build it with s16_taxonomy_figure --taxdump")
    if external is not None:
        frame, resolved = external
        print(f"\n   external species, worst five by F1 ({resolved} of {len(frame)} with a phylum):")
        print(frame.head(5).to_string(index=False))

    print(f"\n{STEP}: {species_path}")
    if phyla is not None:
        print(f"{STEP}: {phyla_path}")
    if external is not None:
        print(f"{STEP}: {external_path}")
    print(f"{STEP}: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
