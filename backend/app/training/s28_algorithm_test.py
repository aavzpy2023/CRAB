"""Step 28 — is the ordering of the algorithms more than fold-to-fold noise?

The paper's contribution is that the algorithm was chosen by comparison rather than by assumption,
and Section 3.2 argues it from an ordering that holds in all five folds. An ordering is not a test:
a reviewer of statistics will ask whether a gap of 0.007 in F1 could be fold noise. This step
answers with the test the question actually calls for, and with no refitting of anything.

**Why not the ordinary paired t-test.** The five folds share training data — any two of them have
about three quarters of their rows in common — so the per-fold scores are positively correlated and
the usual paired t-test treats as independent what is not. Its variance is biased low and its p
value is optimistic. Nadeau and Bengio's correction inflates the variance by the overlap the
resampling creates::

    t = mean(d) / sqrt((1/k + n_test/n_train) * var(d)),    df = k - 1

with ``d`` the per-fold difference in F1 between two models. The ratio ``n_test/n_train`` is taken
from the folds themselves, not assumed: each fold's size is the ``tp + fp + fn + tn`` its row
records. Both p values are reported, the naive one beside the corrected one, so the size of the
correction is visible rather than hidden. **Quote the corrected one.**

**Where the scores come from.** ``s23_fold_composition`` already wrote the per-fold metrics of the
three candidates at each model's own cutoff — these are exactly the values Table 1 summarises, so
the test belongs to the numbers the paper prints. ``s27_logistic_baseline`` is joined in when it is
there, which puts the linear floor in the same table.

**What it cannot say.** Five folds give four degrees of freedom; this test has little power, so a
large p value here is not evidence that two algorithms are equal. The Holm-adjusted column holds
for the family of pairs reported in one run and no other.

Run it from ``backend/``::

    python -m app.training.s28_algorithm_test
    python -m app.training.s28_algorithm_test --run app/training/runs/<date>_<time>/balanced_fit
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

try:
    from app.training.modules.steps import (banner, check_packages, finished_runs, need_file,
                                            require_backend_cwd, step_dir)
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    raise SystemExit(
        "s28: run it from backend/ as a module: python -m app.training.s28_algorithm_test"
    ) from exc

STEP = "s28"

#: The metric the comparison is made on, and the one Section 3.2 reports.
METRIC = "f1"

#: Preferred order in the output, so the model the paper selects heads every pair.
ORDER = ("xgboost", "svm", "random_forest", "logistic")


def fold_scores(run: Path) -> tuple[dict, dict]:
    """Per-fold ``METRIC`` and per-fold test-set size, by model.

    Reads what the earlier steps already wrote; nothing is refitted and nothing is re-scored.
    """
    import pandas as pd

    paths = [need_file(run / "s23_fold_composition" / "fold_metrics.csv",
                       f"{STEP}: run s23_fold_composition first")]
    logistic = run / "s27_logistic_baseline" / "logistic_fold_metrics.csv"
    if logistic.is_file():
        paths.append(logistic)

    frame = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    scores, sizes = {}, {}
    for model, part in frame.groupby("model"):
        part = part.sort_values("fold")
        scores[str(model)] = [float(v) for v in part[METRIC]]
        sizes[str(model)] = [int(v) for v in (part["tp"] + part["fp"] + part["fn"] + part["tn"])]
    return scores, sizes


def overlap_ratio(sizes: list) -> float:
    """``n_test / n_train`` averaged over the folds, the term that corrects the variance.

    Measured rather than assumed: with species-grouped folds the partitions are not of equal
    size, so the idealised ``1/(k-1)`` of a textbook k-fold is only an approximation of them.
    """
    total = sum(sizes)
    return sum(n / (total - n) for n in sizes) / len(sizes)


def corrected_t(differences: list, ratio: float) -> tuple[float, float, float, float]:
    """The naive and the corrected statistic, each with its two-sided p value."""
    from scipy import stats

    k = len(differences)
    mean = sum(differences) / k
    variance = sum((d - mean) ** 2 for d in differences) / (k - 1)
    if variance == 0:
        raise SystemExit(f"{STEP}: the two models score identically in every fold; there is nothing to test")
    naive = mean / math.sqrt(variance / k)
    corrected = mean / math.sqrt((1 / k + ratio) * variance)
    p = lambda t: float(2 * stats.t.sf(abs(t), k - 1))  # noqa: E731 - one expression, used twice
    return naive, p(naive), corrected, p(corrected)


def holm(p_values: list) -> list:
    """Holm-Bonferroni adjusted p values, in the order given."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p_values[i])
        adjusted[i] = min(1.0, running)
    return adjusted


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, help="phase to test (default: the newest balanced_fit)")
    parser.add_argument("--out", type=Path, help="where to write (default: <run>/s28_algorithm_test)")
    args = parser.parse_args(argv)

    require_backend_cwd()
    check_packages()
    banner(STEP, "a corrected resampled t-test over the per-fold F1 of the compared algorithms")

    import pandas as pd

    run = args.run
    if run is None:
        runs = finished_runs("balanced_fit")
        if not runs:
            raise SystemExit(f"{STEP}: no finished balanced_fit phase; name one with --run")
        run = runs[0]

    scores, sizes = fold_scores(run)
    models = [m for m in ORDER if m in scores] + sorted(set(scores) - set(ORDER))
    folds = {len(v) for v in scores.values()}
    if len(folds) != 1:
        raise SystemExit(f"{STEP}: the models were scored over different numbers of folds: {folds}")
    k = folds.pop()
    if k < 3:
        raise SystemExit(f"{STEP}: {k} folds leave too few degrees of freedom for a t-test")

    ratio = overlap_ratio(sizes[models[0]])
    print(f"   {len(models)} models over {k} folds of {run}")
    print(f"   n_test/n_train measured at {ratio:.6f} (an equal-sized {k}-fold would give "
          f"{1 / (k - 1):.6f})")

    rows = []
    for first, second in itertools.combinations(models, 2):
        differences = [a - b for a, b in zip(scores[first], scores[second])]
        naive, p_naive, corrected, p_corrected = corrected_t(differences, ratio)
        rows.append({
            "model_a": first,
            "model_b": second,
            f"mean_{METRIC}_a": sum(scores[first]) / k,
            f"mean_{METRIC}_b": sum(scores[second]) / k,
            "mean_difference": sum(differences) / k,
            "folds_a_wins": sum(1 for d in differences if d > 0),
            "t_paired": naive,
            "p_paired": p_naive,
            "t_corrected": corrected,
            "p_corrected": p_corrected,
        })

    table = pd.DataFrame(rows)
    table["p_corrected_holm"] = holm(list(table["p_corrected"]))

    out = args.out or step_dir(run, __file__)
    table_path = out / "algorithm_test.csv"
    table.to_csv(table_path, index=False)

    meta = {
        "step": STEP,
        "phase": str(run),
        "metric": METRIC,
        "folds": k,
        "models": models,
        "n_test_over_n_train": ratio,
        "fold_sizes": sizes[models[0]],
        "test": "Nadeau and Bengio corrected resampled t-test, two-sided, df = folds - 1",
        "multiplicity": f"Holm-Bonferroni over the {len(rows)} pairs of this run",
        "per_fold": {m: scores[m] for m in models},
        "sources": [str(run / "s23_fold_composition" / "fold_metrics.csv"),
                    str(run / "s27_logistic_baseline" / "logistic_fold_metrics.csv")],
        "nothing_refitted": True,
    }
    meta_path = out / "algorithm_test_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8")

    shown = table[["model_a", "model_b", "mean_difference", "folds_a_wins",
                   "p_paired", "p_corrected", "p_corrected_holm"]]
    print()
    print(shown.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    print(f"\n{STEP}: {table_path}\n{STEP}: {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
