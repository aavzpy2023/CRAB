"""Step 23: what each cross-validation fold of a run holds, and how the model scored on each.

Two tables. ``fold_composition.csv`` is the manuscript's Supplementary Table 1: grouping by
species means a fold cannot be filled to a target size, so the table has to say what the folds
ended up holding — species, sequences of each class, and the score the selected configuration
reached on each one. ``fold_metrics.csv`` is every metric of the main results table fold by fold,
so the text can report a mean and a standard deviation over the folds instead of one number with
no spread.

Nothing is refitted. The split is recomputed from the run's own ``run_config.json`` (seed, test
size, folds, stratification) and from the table it was built on, and is then checked against the
``cv_fold_class_counts`` that the training wrote. A mismatch aborts the step: a fold table that
does not describe the folds the model was trained on is worse than no table. The metrics come
from the out-of-fold probabilities the training saved under ``oof/``, scored at the run's own
cutoff, so a sequence is always measured by a model that never saw it.

Only the label and group columns of the table are read, so the 64 features of a multi-GB table
never enter memory.

Run it from ``backend/``::

    python -m app.training.s23_fold_composition                    # the newest full run
    python -m app.training.s23_fold_composition --run app/training/runs/<date>_<time>/full
    python -m app.training.s23_fold_composition --run app/training/runs/<date>_<time>/balanced_fit
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from app.training.modules.dataset import GROUP_COLUMN, LABEL_COLUMN, sha256_file, train_test_indices
    from app.training.modules.steps import banner, finished_runs, need_file, require_backend_cwd, step_dir
    from app.training.modules.tuning import make_folds
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s23_fold_composition\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s23"

#: Label of the positive class in the training table.
NCRNA = 1


def read_config(run: Path) -> dict:
    """The settings the training recorded, refusing a run that cannot be reproduced from them."""
    config = json.loads(need_file(run / "run_config.json", "a finished training phase writes it")
                        .read_text(encoding="utf-8"))
    if not config.get("grouped_split"):
        raise SystemExit(f"{STEP}: {run} was not split by species, so its folds hold no species to count")
    missing = [key for key in ("seed", "cv", "test_size", "stratify", "cv_fold_class_counts") if key not in config]
    if missing:
        raise SystemExit(f"{STEP}: {run}/run_config.json has no {', '.join(missing)}; rerun that phase")
    return config


def load_labels(path: Path):
    """The label and species of every row, in table order: all the split needs."""
    import pandas as pd

    frame = pd.read_csv(path, usecols=[LABEL_COLUMN, GROUP_COLUMN])
    if frame[GROUP_COLUMN].isna().any():
        raise SystemExit(f"{STEP}: {path} leaves {int(frame[GROUP_COLUMN].isna().sum())} rows without a species")
    return frame[LABEL_COLUMN].to_numpy(), frame[GROUP_COLUMN].to_numpy()


def fold_rows(y, groups, config: dict):
    """One row per validation fold, rebuilt exactly as the training built them.

    Returns ``(rows, validation indices of each fold, train indices, test indices)``.
    """
    import numpy as np

    train_idx, test_idx = train_test_indices(y, groups, config["test_size"], config["seed"], config["stratify"])
    y_train, g_train = y[train_idx], groups[train_idx]
    folds = make_folds(g_train, config["cv"], config["seed"], config["stratify"])
    rows, splits = [], []
    for fold, (_, val) in enumerate(folds.split(np.zeros(len(y_train)), y_train, g_train)):
        splits.append(val)
        species, counts = np.unique(g_train[val], return_counts=True)
        is_ncrna = y_train[val] == NCRNA
        with_ncrna = set(g_train[val][is_ncrna])
        rows.append({
            "fold": fold,
            "n_species": int(len(species)),
            "n_species_both_classes": int(len(with_ncrna & set(g_train[val][~is_ncrna]))),
            "n_ncRNA": int(is_ncrna.sum()),
            "n_coding": int((~is_ncrna).sum()),
            "n_sequences": int(len(val)),
            "largest_species": int(counts.max()),
        })
    return rows, splits, train_idx, test_idx


def check_against_training(rows: list, config: dict) -> None:
    """Refuse to publish folds that are not the ones the model was trained on."""
    recorded = config["cv_fold_class_counts"]
    if len(recorded) != len(rows):
        raise SystemExit(f"{STEP}: the run recorded {len(recorded)} folds and this split gives {len(rows)}")
    for row, was in zip(rows, recorded):
        if (row["n_ncRNA"], row["n_coding"]) != (was["n_ncRNA"], was["n_coding"]):
            raise SystemExit(
                f"{STEP}: fold {row['fold']} holds {row['n_ncRNA']} ncRNA and {row['n_coding']} coding "
                f"sequences here, but the training recorded {was['n_ncRNA']} and {was['n_coding']}. The "
                "table or the settings are not the ones that run was trained on, so these folds describe "
                "nothing. Name the right table with --table.")


def add_fold_scores(rows: list, run: Path, scoring: str) -> list:
    """The score each model's selected configuration reached on each fold, when the search left it."""
    import pandas as pd

    models = []
    for path in sorted(run.glob("cv_results_*.csv")):
        model = path.stem[len("cv_results_"):]
        search = pd.read_csv(path)
        best = search.loc[search["rank_test_score"].idxmin()]
        column = f"{scoring}_{model}"
        for row in rows:
            split = f"split{row['fold']}_test_score"
            if split in search.columns:
                row[column] = round(float(best[split]), 6)
        models.append(model)
    return models


def read_cutoffs(run: Path) -> dict:
    """The cutoff each model was given, from the run's own results table."""
    import pandas as pd

    results = run / "results.csv"
    if not results.is_file():
        return {}
    frame = pd.read_csv(results)
    return dict(zip(frame["model"], frame["threshold"]))


def fold_metrics(run: Path, y_train, splits: list, cutoffs: dict) -> list:
    """Every metric of the results table, fold by fold, from the saved out-of-fold probabilities.

    A sequence is scored by the fold's own model, which never saw it, so these are honest
    estimates and their spread is what the text means by stability across taxonomic partitions.
    """
    import numpy as np
    from sklearn.metrics import matthews_corrcoef

    rows = []
    for path in sorted((run / "oof").glob("*.npz")) if (run / "oof").is_dir() else []:
        model = path.stem
        if model not in cutoffs:
            raise SystemExit(f"{STEP}: {run}/results.csv gives no cutoff for {model}, which has out-of-fold scores")
        saved = np.load(path)
        scores, labels = saved["scores"], saved["y"]
        if len(labels) != len(y_train) or not np.array_equal(labels, y_train):
            raise SystemExit(
                f"{STEP}: {path} holds {len(labels)} labels and this training partition has {len(y_train)}"
                if len(labels) != len(y_train) else
                f"{STEP}: the labels in {path} are not those of this training partition, in this order, so "
                "its probabilities cannot be matched to these folds")
        predicted = (scores > cutoffs[model]).astype(int)
        for fold, val in enumerate(splits):
            truth, guess = labels[val], predicted[val]
            tp = int(((guess == 1) & (truth == 1)).sum())
            fp = int(((guess == 1) & (truth == 0)).sum())
            fn = int(((guess == 0) & (truth == 1)).sum())
            tn = int(((guess == 0) & (truth == 0)).sum())
            rows.append({
                "model": model, "fold": fold, "threshold": float(cutoffs[model]),
                "accuracy": (tp + tn) / len(truth),
                "precision": tp / (tp + fp) if tp + fp else float("nan"),
                "recall": tp / (tp + fn) if tp + fn else float("nan"),
                "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
                "specificity": tn / (tn + fp) if tn + fp else float("nan"),
                "mcc": float(matthews_corrcoef(truth, guess)),
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            })
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, help="training phase to describe (default: the newest full one)")
    parser.add_argument("--table", type=Path, help="training table (default: the one the run recorded)")
    parser.add_argument("--out", type=Path, help="where to write (default: <run>/s23_fold_composition)")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, "composition of the cross-validation folds")

    import pandas as pd

    run = args.run
    if run is None:
        runs = finished_runs("full")
        if not runs:
            raise SystemExit("no finished full run; name one with --run")
        run = runs[0]
    config = read_config(run)

    table = args.table or Path(config.get("cli_args", {}).get("table", ""))
    if not table or not Path(table).is_file():
        raise SystemExit(f"{STEP}: {run} was trained on {table or 'a table it did not record'}, which is not "
                         "here; name it with --table")
    table = need_file(Path(table))

    y, groups = load_labels(table)
    rows, splits, train_idx, test_idx = fold_rows(y, groups, config)
    check_against_training(rows, config)
    models = add_fold_scores(rows, run, config.get("scoring", "f1"))
    cutoffs = read_cutoffs(run)
    metrics = fold_metrics(run, y[train_idx], splits, cutoffs)

    frame = pd.DataFrame(rows)
    out = args.out or step_dir(run, __file__)
    out.mkdir(parents=True, exist_ok=True)
    counts_path = out / "fold_composition.csv"
    frame.to_csv(counts_path, index=False)
    metrics_path = out / "fold_metrics.csv"
    summary = None
    if metrics:
        scored = pd.DataFrame(metrics)
        scored.to_csv(metrics_path, index=False)
        columns = ["accuracy", "precision", "recall", "f1", "specificity", "mcc"]
        summary = scored.groupby("model")[columns].agg(["mean", "std"]).round(6)

    train_species, test_species = set(groups[train_idx]), set(groups[test_idx])
    meta = {
        "step": STEP,
        "run": str(run),
        "table": {"file": str(table), "bytes": table.stat().st_size, "sha256": sha256_file(table)},
        "settings": {key: config[key] for key in ("seed", "cv", "test_size", "stratify")},
        "scoring": config.get("scoring", "f1"),
        "models": models,
        "cutoffs": {model: float(value) for model, value in cutoffs.items()},
        "agrees_with_cv_fold_class_counts": True,
        "metrics_from_out_of_fold_probabilities": bool(metrics),
        "partitions": {
            "train": {"sequences": int(len(train_idx)), "species": len(train_species)},
            "test": {"sequences": int(len(test_idx)), "species": len(test_species)},
            "species_in_both": len(train_species & test_species),
        },
    }
    meta_path = out / "fold_composition_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    print(frame.to_string(index=False))
    print(f"\n   training partition: {len(train_idx):,} sequences, {len(train_species)} species")
    print(f"   test partition:     {len(test_idx):,} sequences, {len(test_species)} species, "
          f"{len(train_species & test_species)} of them also in training")
    print(f"   species per fold:   {frame['n_species'].min()} to {frame['n_species'].max()} "
          f"(mean {frame['n_species'].mean():.1f})")
    print(f"   sequences per fold: {frame['n_sequences'].min():,} to {frame['n_sequences'].max():,}")
    if summary is not None:
        print("\n   over the folds, out-of-fold, at each model's own cutoff:")
        print(summary.to_string())
    print(f"\n{STEP}: {counts_path}\n{STEP}: {meta_path}")
    if summary is not None:
        print(f"{STEP}: {metrics_path}")
    else:
        print(f"{STEP}: {run}/oof holds no saved probabilities, so no metric has a spread over the folds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
