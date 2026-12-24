"""Step 21: draw how CRAB's errors on the Rfam validation set divide among the RNA classes.

One bar per class, the share of its sequences CRAB called coding, after the co-author's figure. The
set holds no coding sequences, so an error here is always a missed ncRNA and the bar is the
complement of that class's sensitivity. **Each bar carries its own denominator**: cis-regulatory is
most of the set, so a count of errors would rank the classes by size rather than by difficulty.

Everything comes from step 14's ``rfam_validation.csv``, the whole set and the one without the
sequences BLASTN placed close to a training sequence, which is why the numbers beside the figure,
in ``rfam_error_rate.csv``, carry both.

Step 14 must have run first; it is not part of ``s00_run_all``.

Run it from ``backend/``::

    python -m app.training.s21_rfam_error_figure                   # the newest full run
    python -m app.training.s21_rfam_error_figure --run app/training/runs/<date>_<time>/full
"""
import argparse
from pathlib import Path

try:
    from app.training.modules import paper_style as ps
    from app.training.modules.steps import banner, finished_runs, need_file, require_backend_cwd, step_dir
    from app.training.s14_validate_rfam import WHOLE_SET, WITHOUT_SIMILAR
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s21_rfam_error_figure\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s21"

#: One colour per class, in the order the bars are drawn, worst last. Okabe-Ito, safe in grayscale.
COLOURS = ("#0072B2", "#009E73", "#56B4E9", "#D55E00")


def load_errors(path: Path):
    """One row per RNA class: its size and the share CRAB missed, in both sequence sets."""
    import pandas as pd

    table = pd.read_csv(path)
    classes = table[table["grouping"] == "rna_class"]
    if classes.empty:
        raise SystemExit(f"{path} holds no rna_class rows; rerun step 14")
    wide = classes.pivot(index="group", columns="sequence_set", values=["n", "sensitivity"])
    missing = {WHOLE_SET, WITHOUT_SIMILAR} - set(wide.columns.get_level_values(1))
    if missing:
        raise SystemExit(f"{path} does not hold the {', '.join(sorted(missing))} set; rerun step 14")
    errors = pd.DataFrame({
        "rna_class": wide.index,
        "n": wide[("n", WHOLE_SET)].to_numpy(),
        "error_rate": 1 - wide[("sensitivity", WHOLE_SET)].to_numpy(),
        "n_without_similarity": wide[("n", WITHOUT_SIMILAR)].to_numpy(),
        "error_rate_without_similarity": 1 - wide[("sensitivity", WITHOUT_SIMILAR)].to_numpy(),
    })
    # The pivot widens the counts to float, and a denominator printed as 132.0 is a defect.
    errors[["n", "n_without_similarity"]] = errors[["n", "n_without_similarity"]].astype(int)
    return errors.sort_values("error_rate").reset_index(drop=True)


def figure_errors(table, out: Path, source: Path, venue: str) -> Path:
    fig, ax = ps.figure(width="onehalf", height=0.52, venue=venue)
    at = range(len(table))
    percent = table["error_rate"] * 100
    ax.barh(at, percent, height=0.62, color=COLOURS[-len(table):], edgecolor="none")
    for y, (value, size) in enumerate(zip(percent, table["n"])):
        ax.annotate(f"{value:.2f} %  (n = {size:,})", (value, y), xytext=(4, 0),
                    textcoords="offset points", va="center", fontsize=7)
    ax.set_yticks(at, table["rna_class"])
    ax.set_xlim(0, percent.max() * 1.45)
    ax.set_xlabel("Sequences classified as coding (%)")
    ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return ps.save(fig, out / "fig_rfam_error_rate.pdf", data=[str(source)],
                   rows=f"{table['n'].sum():,} sequences in {len(table)} RNA classes", also=["png"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, help="run scored by step 14 (default: the newest full one)")
    parser.add_argument("--out", type=Path, help="where to write (default: <run>/s21_rfam_error_figure)")
    parser.add_argument("--venue", default="default", choices=sorted(ps.VENUES),
                        help="journal, for the column width")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, "the Rfam validation errors, class by class")

    import matplotlib
    matplotlib.use("Agg")  # no display on a training machine or over SSH

    run = args.run
    if run is None:
        runs = finished_runs("full")
        if not runs:
            raise SystemExit("no finished full run; name one with --run")
        run = runs[0]
    source = need_file(run / "s14_validate_rfam" / "rfam_validation.csv", "step 14 writes it")
    table = load_errors(source)
    out = args.out or step_dir(run, __file__)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "rfam_error_rate.csv", index=False)
    path = figure_errors(table, out, source, args.venue)

    for row in table.itertuples():
        print(f"   {row.rna_class:>14}: {row.error_rate * 100:5.2f} % of {row.n:,} missed "
              f"| without training similarity {row.error_rate_without_similarity * 100:5.2f} % "
              f"of {row.n_without_similarity:,}")
    print(f"   {path}  (+ .png, + .prov.json)\n   {out / 'rfam_error_rate.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
