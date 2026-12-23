"""Step 10 — explain a trained model with SHAP, and nothing else.

What the model learned is a separate question from how well it scores, so this is a step of its own:
it starts from a finished run, needs no training, and can be applied long after the fact. It answers
which of the 64 trinucleotide frequencies move the prediction, by how much, and in which direction.

It explains the model the run itself selected, read from ``results.csv`` by training CV F1, never the
first file in ``models/``. The rows explained are the run's own training partition, rebuilt from the
table with the run's seed and checked against the ``train_idx_sha256`` recorded in
``run_config.json``: if the digest does not match, the table has changed since the fit and the step
refuses rather than explain a model with rows it never saw.

The decision threshold plays no part here. SHAP values decompose the model's raw output, which exists
before any cutoff is applied, so an explanation is unchanged by where the threshold sits.

Only tree models can be explained this way. ``TreeExplainer`` is exact for them, while the SVM would
need a sampling explainer, a different method with a different error, and the paper compares none of
that. The step says so instead of silently switching.

Needs the optional extras: ``pip install -e ".[interpret]"``.

Run it from ``backend/``::

    python -m app.training.s10_shap --run app/training/runs/balanced_fit_20261222_1843
    python -m app.training.s10_shap --sample 20000 --top 5
"""
import argparse
import json
from pathlib import Path
from typing import List, Optional

try:
    from app.training import DEFAULT_SEED
    from app.training.modules.dataset import FEATURE_COLUMNS, load_table, train_test_indices
    from app.training.modules.pipeline import data_fingerprint, select_winner
    from app.training.modules.steps import banner, finished_runs, need_file, require_backend_cwd
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s10_shap\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s10"
#: Models ``TreeExplainer`` is exact for. The SVM is absent on purpose; see the module docstring.
EXPLAINABLE = ("xgboost", "random_forest")
INSTALL_HINT = 'pip install -e ".[interpret]"'


def need_interpret_packages() -> None:
    """The plotting stack is an optional extra, so a clone that only trains does not carry it."""
    import importlib.util

    missing = [name for name in ("shap", "matplotlib") if not importlib.util.find_spec(name)]
    if missing:
        raise SystemExit(f"Step 10 needs: {', '.join(missing)}\nInstall them with: {INSTALL_HINT}")


def newest_run() -> Path:
    """The most recent finished run that has fitted models to explain."""
    for pattern in ("balanced_fit_*", "balanced_*", "full_*"):
        for run in finished_runs(pattern):
            if (run / "models").is_dir() and (run / "results.csv").is_file():
                return run
    raise SystemExit("No finished run with models/ found; pass --run")


def shap_folder(run: Path) -> Path:
    """Where a run's SHAP output lives: ``runs/shap/<run name>/``.

    Beside the runs rather than inside one, so that every explanation this project has produced is
    in one place and a reviewer can see at a glance which runs were explained, instead of opening
    each run to find out. The folder is named after the run, which is what ties the two together;
    `run_config.json` is not duplicated here, since the run it names is one directory away.

    It is not itself a run: it has no ``run_config.json``, so ``finished_runs`` never returns it.
    """
    return run.parent / "shap" / run.name


def model_path(run: Path, name: str) -> Path:
    return need_file(run / "models" / f"{name}.joblib",
                     f"run {run.name} has no fitted {name}; it may have been a tune-only run")


def rows_of_the_fit(run: Path, table_path: Optional[str], partition: str):
    """``(X, label)`` of the partition to explain, verified against the run's own split digest."""
    config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    args = config.get("cli_args", {})
    path = Path(table_path or args.get("table") or "")
    need_file(path, "the table this run was fitted on; pass --table if it moved")

    table, y, groups = load_table(path)
    X = table[FEATURE_COLUMNS]
    train_idx, test_idx = train_test_indices(
        y, groups,
        test_size=args.get("test_size", 0.2),
        seed=args.get("seed", DEFAULT_SEED),
        stratify=args.get("stratify", True),
    )
    recorded = config.get("fingerprint", {}).get("train_idx_sha256")
    rebuilt = data_fingerprint(X, y, groups, train_idx)["train_idx_sha256"]
    if recorded and recorded != rebuilt:
        raise SystemExit(
            f"The split does not reproduce: {path} is not the table this run was fitted on, or its\n"
            f"rows have changed. Explaining it would describe rows the model never saw.\n"
            f"  recorded in run_config.json: {recorded}\n"
            f"  rebuilt from the table now:  {rebuilt}"
        )
    index = {"train": train_idx, "test": test_idx, "all": None}[partition]
    if index is None:
        return X, "the whole dataset"
    return X.iloc[index], f"the {partition} partition"


def shap_matrix(model, X):
    """SHAP values of the positive class as an ``(n_rows, 64)`` array.

    A binary forest returns one matrix per class and a booster returns one; the positive class is
    taken in both cases, so a figure means the same thing whichever model produced it.
    """
    import shap

    values = shap.TreeExplainer(model)(X).values
    return values[..., 1] if values.ndim == 3 else values


def write_importance(path: Path, values, columns: List[str]) -> List[str]:
    """Per-trinucleotide importance, ranked. Returns the feature names in that order."""
    import numpy as np
    import pandas as pd

    table = pd.DataFrame({
        "trinucleotide": columns,
        "mean_abs_shap": np.abs(values).mean(axis=0),
        "mean_shap": values.mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    table.insert(0, "rank", table.index + 1)
    table.to_csv(path, index=False)
    return table["trinucleotide"].tolist()


def interaction_partners(values, X, features: List[str], seed: int, repeats: int = 10):
    """``(partner per feature, how the repeats voted)``: the trinucleotide SHAP finds interacting
    most with each one, and whether that answer survives being asked again.

    ``shap.approximate_interactions`` ranks on 10,000 rows drawn with numpy's global generator and
    no seed of its own, so above that many rows it can answer differently on every call with the
    same data. Seeding it makes the figure reproducible, which it was not before. The vote says
    whether the answer is worth putting in a sentence: a partner that wins 10 times out of 10 is a
    finding, one that wins 4 times is an artefact of which rows were drawn.

    It picks by approximate interaction strength, NOT by co-occurrence, which is what the paper has
    to say. Seeding numpy's global generator is a side effect, and the only way in: the function
    takes no random_state.
    """
    from collections import Counter

    import numpy as np
    import shap

    def top_partner(step: int) -> str:
        np.random.seed(seed + step)
        return str(X.columns[shap.approximate_interactions(feature, values, X)[0]])

    chosen, votes = {}, {}
    for feature in features:
        tally = Counter(top_partner(step) for step in range(repeats))
        # The majority, not the first draw: on this data the first draw returned a partner that
        # won 2 times out of 10, which would have put a minority answer in the figure.
        chosen[feature] = tally.most_common(1)[0][0]
        votes[feature] = dict(tally.most_common())
    return chosen, votes


def draw(values, X, out: Path, ranked: List[str], top: int, partners: dict) -> None:
    """The three figures the interpretability section uses: a quick look, not the paper's (step 11)."""
    import matplotlib
    matplotlib.use("Agg")  # no display on a training machine or over SSH
    import matplotlib.pyplot as plt
    import shap

    def save(stem):
        for suffix in (".pdf", ".png"):
            plt.savefig(out / f"{stem}{suffix}", dpi=300, bbox_inches="tight")
        plt.close("all")

    shap.summary_plot(values, X, show=False, max_display=min(20, len(ranked)))
    save("shap_summary")
    shap.summary_plot(values, X, show=False, plot_type="bar", max_display=min(20, len(ranked)))
    save("shap_bar")

    for feature in ranked[:top]:
        shap.dependence_plot(feature, values, X, interaction_index=partners[feature], show=False)
        save(f"shap_dependence_{feature}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", help="finished run folder (default: the newest with models/)")
    parser.add_argument("--model", choices=EXPLAINABLE, help="default: the run's own winner by CV F1")
    parser.add_argument("--table", help="override the table named in run_config.json")
    parser.add_argument("--on", default="train", choices=("train", "test", "all"),
                        help="rows to explain (default: train, the partition the model was fitted on)")
    parser.add_argument("--sample", type=int, help="explain this many rows, drawn with --seed")
    parser.add_argument("--top", type=int, default=3, help="dependence plots for the top N (default 3)")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args(argv)

    require_backend_cwd()
    need_interpret_packages()
    banner(STEP, "SHAP interpretability")

    import joblib

    run = Path(args.run) if args.run else newest_run()
    name = args.model
    if name is None:
        winner = select_winner(run)
        name = str(winner["model"])
        print(f"   winner of {run.name}: {name} (cv_f1 {float(winner['cv_f1']):.4f})")
    if name not in EXPLAINABLE:
        raise SystemExit(
            f"{name} cannot be explained with TreeExplainer, which is exact only for tree models.\n"
            f"Pass --model with one of: {', '.join(EXPLAINABLE)}."
        )

    model = joblib.load(model_path(run, name))
    X, where = rows_of_the_fit(run, args.table, args.on)
    if args.sample and args.sample < len(X):
        X = X.sample(args.sample, random_state=args.seed).sort_index()
        where += f", {args.sample} rows sampled at seed {args.seed}"
    print(f"   explaining {len(X):,} rows of {where} with {len(X.columns)} features")

    out = shap_folder(run)
    out.mkdir(parents=True, exist_ok=True)
    values = shap_matrix(model, X)
    ranked = write_importance(out / "shap_importance.csv", values, list(X.columns))
    partners, votes = interaction_partners(values, X, ranked[:args.top], args.seed)
    draw(values, X, out, ranked, args.top, partners)

    import numpy as np
    # Plain string and integer arrays, never object arrays: the file must load with
    # allow_pickle=False, so that reading it can never execute code.
    np.savez_compressed(out / "shap_values.npz", values=values,
                        columns=np.asarray(list(X.columns), dtype="U8"),
                        rows=np.asarray(X.index, dtype=np.int64))
    (out / "shap_config.json").write_text(json.dumps({
        "run": str(run), "model": name, "partition": args.on, "n_rows": int(len(X)),
        "sample": args.sample, "seed": args.seed,
        "top_features": ranked[:args.top], "interaction_partners": partners,
        # How the repeated draws voted. A partner that does not win every time must not be named
        # in the manuscript as if it were the answer.
        "interaction_partner_votes": votes,
        "mean_abs_shap_top": {f: float(np.abs(values[:, list(X.columns).index(f)]).mean())
                              for f in ranked[:args.top]},
    }, indent=2) + "\n", encoding="utf-8")

    print(f"   top {args.top}: " + ", ".join(
        f"{f} (with {partners[f]}, {votes[f][partners[f]]}/{sum(votes[f].values())} draws)"
        for f in ranked[:args.top]))
    print(f"   written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
