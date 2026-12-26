"""Step 27 — what a linear model reaches on the same 64 features, under the same protocol.

The paper's contribution is that the algorithm was chosen by comparison rather than by assumption.
Step 26 asked what a one-line rule achieves; this asks the sharper form of the same question: what
does gradient boosting add over a *fitted linear model* on identical inputs? A logistic regression
on the 64 normalized trinucleotide frequencies is the floor the three compared learners have to
clear, and it is the baseline a reviewer reaches for first.

Nothing about the comparison is re-run. The step rebuilds the balanced phase's own table from the
FASTA files that phase recorded, **refuses to go on unless the data fingerprint matches the one
stored in its ``run_config.json``** — same rows, same order, same split — and then puts the logistic
regression through the identical protocol: the same grid search over the same species-grouped folds,
the same F1-maximising cutoff read off out-of-fold probabilities, the same held-out partition. The
per-fold metrics are computed exactly as ``s23_fold_composition`` computes them for the other three,
so the result can be set beside Table 1 as a fourth column without any further arithmetic.

The logistic regression is **not** a candidate for the released model and the search space is
deliberately small (one penalty strength): widening it would turn a baseline into a fourth
competitor, which is not what the manuscript claims to have compared.

Run it from ``backend/``::

    python -m app.training.s27_logistic_baseline
    python -m app.training.s27_logistic_baseline --run app/training/runs/<date>_<time>/balanced_fit
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

try:
    from app.training.modules.dataset import prepare_table, read_exclusions, sha256_file, split_xy
    from app.training.modules.pipeline import compare_models, data_fingerprint
    from app.training.modules.steps import (banner, check_packages, finished_runs, need_file,
                                            require_backend_cwd, step_dir)
    from app.training.s23_fold_composition import (check_against_training, fold_rows, read_config,
                                                   read_cutoffs)
    from app.training.s23_fold_composition import fold_metrics as oof_fold_metrics
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s27_logistic_baseline\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s27"

#: The baseline's name in every table this step writes, and in ``get_model_specs``.
MODEL = "logistic"

#: Metrics Table 1 reports, in its own order.
METRICS = ("accuracy", "precision", "recall", "f1", "specificity", "mcc")


def sources(run: Path, config: dict, args) -> tuple[dict, frozenset, dict]:
    """The FASTA payloads, exclusions and provenance of the phase being matched.

    The table itself is deliberately not reused: it is rebuilt in memory from the same FASTA, so a
    missing or edited cached table cannot change what the baseline is fitted on. The exclusions are
    part of the table's identity, which is why they are read again rather than assumed.

    **The payload is ordered ncRNA first, coding second**, which is the order the CLI builds it in
    (it collects every class but ``coding_protein``, then appends that one). ``build_table`` appends
    rows in that order, so any other order gives the same sequences a different row order, a
    different fingerprint and different folds.
    """
    recorded = config.get("cli_args") or {}
    paths = {
        "ncRNA": args.ncRNA or recorded.get("ncRNA"),
        "coding_protein": args.coding_protein or recorded.get("coding_protein"),
    }
    missing = [cls for cls, path in paths.items() if not path]
    if missing:
        raise SystemExit(f"{STEP}: {run} recorded no {', '.join(missing)} FASTA; name it on the command line")
    files = {cls: need_file(Path(path), "the FASTA the matched phase was built from")
             for cls, path in paths.items()}
    exclude_file = args.exclude_file or recorded.get("exclude_file")
    exclude = frozenset(read_exclusions(exclude_file)) if exclude_file else frozenset()
    provenance = {"fasta_sha256": {cls: sha256_file(path) for cls, path in sorted(files.items())},
                  "source_paths": {cls: str(path.resolve()) for cls, path in sorted(files.items())}}
    if exclude:
        provenance["excluded_assemblies"] = {"file": str(Path(exclude_file).resolve()),
                                             "sha256": sha256_file(exclude_file),
                                             "labels": sorted(exclude)}
    return {cls: path.read_bytes() for cls, path in files.items()}, exclude, provenance


def check_same_data(run: Path, config: dict, fingerprint: dict) -> None:
    """Refuse a baseline fitted on anything but the rows and the split of the matched phase."""
    stored = config.get("fingerprint") or {}
    for key in ("data_sha256", "train_idx_sha256"):
        if stored.get(key) and stored[key] != fingerprint[key]:
            raise SystemExit(
                f"{STEP}: the table rebuilt here does not match {run} ({key}: {fingerprint[key][:12]}… "
                f"against {stored[key][:12]}…), so the baseline would be read on other rows or another "
                "split than Table 1. Check the FASTA files and the exclusions that phase recorded.")


def pooled_auc(out: Path) -> float:
    """Area under the ROC curve over the pooled out-of-fold scores.

    Section 3.2 compares the three learners without a threshold on exactly this quantity, so the
    baseline has to be read the same way; the ``roc_auc`` of ``results.csv`` is the held-out one.
    """
    import numpy as np
    from sklearn.metrics import roc_auc_score

    saved = np.load(need_file(out / "oof" / f"{MODEL}.npz", "compare_models writes it"))
    return float(roc_auc_score(saved["y"], saved["scores"]))


def summarise(frame, columns=METRICS):
    """Mean and SD of each metric over the folds, per model: the form Table 1 prints."""
    return frame.groupby("model")[list(columns)].agg(["mean", "std"]).round(6)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, help="phase to match (default: the newest balanced_fit)")
    parser.add_argument("--coding_protein", help="coding FASTA (default: the one that phase recorded)")
    parser.add_argument("--ncRNA", help="ncRNA FASTA (default: the one that phase recorded)")
    parser.add_argument("--exclude-file", dest="exclude_file",
                        help="assemblies out of training (default: the file that phase recorded)")
    parser.add_argument("--jobs", type=int, help="threads for the search (default: all but two)")
    parser.add_argument("--out", type=Path, help="where to write (default: <run>/s27_logistic_baseline)")
    args = parser.parse_args(argv)

    require_backend_cwd()
    check_packages()
    banner(STEP, "a logistic regression on the same features, under the same protocol")

    import pandas as pd

    run = args.run
    if run is None:
        runs = finished_runs("balanced_fit")
        if not runs:
            raise SystemExit(f"{STEP}: no finished balanced_fit phase; name one with --run")
        run = runs[0]
    config = read_config(run)

    fasta, exclude, provenance = sources(run, config, args)
    table, status = prepare_table(None, fasta, provenance, exclude=exclude)
    X, y, groups = split_xy(table)
    if groups is None:
        raise SystemExit(f"{STEP}: the rebuilt table has no species column, so the split cannot be grouped")
    rows, splits, train_idx, test_idx = fold_rows(y, groups, config)
    check_against_training(rows, config)
    check_same_data(run, config, data_fingerprint(X, y, groups, train_idx))
    print(f"   table {status}: {len(X):,} sequences, {len(set(groups))} species, "
          f"matched to {run} by fingerprint")

    out = args.out or step_dir(run, __file__)
    comparison = compare_models(
        X, y, groups, [MODEL],
        test_size=config["test_size"], cv=config["cv"], scoring=config.get("scoring", "f1"),
        n_iter=config.get("n_iter"), min_f1=config.get("min_f1", 0.95),
        stratify=config["stratify"], min_species_n=config.get("min_species_n", 10),
        class_balance=config.get("class_balance", "none"), seed=config["seed"], n_jobs=args.jobs,
        output_dir=out, extra_config={"baseline_for": str(run), "baseline_of": MODEL},
    )

    pooled = pooled_auc(out)
    folds = pd.DataFrame(oof_fold_metrics(out, y[train_idx], splits, read_cutoffs(out)))
    if folds.empty:
        raise SystemExit(f"{STEP}: {out} holds no out-of-fold probabilities, so the baseline has no spread")
    folds_path = out / "logistic_fold_metrics.csv"
    folds.to_csv(folds_path, index=False)

    compared = run / "s23_fold_composition" / "fold_metrics.csv"
    together = pd.concat([pd.read_csv(compared), folds], ignore_index=True) if compared.is_file() else folds
    summary = summarise(together)
    summary_path = out / "table1_with_logistic.csv"
    summary.to_csv(summary_path)

    result = comparison.results.iloc[0]
    scoring = config.get("scoring", "f1")
    meta = {
        "step": STEP,
        "matched_phase": str(run),
        "model": MODEL,
        "best_params": result["best_params"],
        f"cv_{scoring}": float(result[f"cv_{scoring}"]),
        "threshold": float(result["threshold"]),
        "grid_extended": bool(result["grid_extended"]),
        "grid_edges": result["grid_edges"],
        "held_out": {metric: float(result[metric]) for metric in METRICS if metric in result},
        "roc_auc_held_out": float(result["roc_auc"]) if "roc_auc" in result else None,
        "roc_auc_out_of_fold": pooled,
        "out_of_fold": {metric: {"mean": float(summary.loc[MODEL, (metric, "mean")]),
                                 "sd": float(summary.loc[MODEL, (metric, "std")])} for metric in METRICS},
        "folds": len(folds),
        "partitions": {"train": int(len(train_idx)), "test": int(len(test_idx))},
        "fold_composition_agrees": True,  # check_against_training raised otherwise
        "compared_models_from": str(compared) if compared.is_file() else None,
        "provenance": provenance,
    }
    meta_path = out / "logistic_baseline_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")

    print(f"\n   out-of-fold over the {len(folds)} folds, at the F1-maximising cutoff "
          f"{result['threshold']:.4f} (pooled out-of-fold AUC {pooled:.4f}):")
    print(summary.to_string())
    print(f"\n{STEP}: {folds_path}\n{STEP}: {summary_path}\n{STEP}: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
