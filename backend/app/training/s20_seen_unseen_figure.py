"""Step 20: does CRAB lose F1 on species its training never saw?

One box per group, seen and unseen, with a point per external species, after the co-author's figure,
and the Mann-Whitney U test (two-sided) between the two groups. The axis is split: nearly every
species is above 0.9, so that part is enlarged and the rest is compressed below it. Everything comes from step 7's
``external_validation.csv``, including which species training saw, which depends on the model.

The numbers the text quotes go beside the figure, in ``seen_unseen_f1.csv``. A large p there means
that no difference was detected, not that the groups are equal: the seen group is small.

Step 7 must have run first, as it does in ``s00_run_all``.

Run it from ``backend/``::

    python -m app.training.s20_seen_unseen_figure                   # the newest full run
    python -m app.training.s20_seen_unseen_figure --run app/training/runs/<date>_<time>/full
"""
import argparse
from pathlib import Path

try:
    from app.training.modules import paper_style as ps
    from app.training.modules.steps import banner, finished_runs, need_file, require_backend_cwd, step_dir
    from app.training.s19_external_validation_figure import ARCHAEA
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s20_seen_unseen_figure\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s20"

#: Value of ``seen_in_training``, name and box colour of each group, left to right.
GROUPS = ((True, "Seen", "#56B4E9"), (False, "Unseen", "#E69F00"))

#: Where the enlarged part of the axis starts. The two parts meet here, so no F1 can fall between them.
SPLIT = 0.88


def load_scores(path: Path):
    """The F1 of every external species and whether training saw it."""
    import pandas as pd

    table = pd.read_csv(path)
    if table["seen_in_training"].isna().any():
        raise SystemExit(f"{path} does not say which species training saw; rerun step 7 with --run")
    table["seen_in_training"] = table["seen_in_training"].astype(bool)
    if table["seen_in_training"].nunique() < 2:
        raise SystemExit(f"{path} holds only one of the two groups, so there is nothing to compare")
    return table


def summarise(table):
    """One row per group: its size, the spread of its F1, its U, and the p both groups share."""
    import pandas as pd
    from scipy.stats import mannwhitneyu

    f1 = {seen: table.loc[table["seen_in_training"] == seen, "f1"] for seen, _, _ in GROUPS}
    rows = []
    for seen, name, _ in GROUPS:
        # Asymptotic because the exact distribution assumes no ties, and several species score 1.
        test = mannwhitneyu(f1[seen], f1[not seen], alternative="two-sided", method="asymptotic")
        species = table.loc[table["seen_in_training"] == seen, "species"]
        rows.append({"group": name.lower(), "species": len(species),
                     "archaea": int(species.isin(ARCHAEA).sum()),
                     "f1_median": f1[seen].median(), "f1_q1": f1[seen].quantile(0.25),
                     "f1_q3": f1[seen].quantile(0.75), "f1_mean": f1[seen].mean(),
                     "f1_min": f1[seen].min(), "f1_max": f1[seen].max(),
                     "mann_whitney_u": test.statistic, "p_two_sided": test.pvalue})
    return pd.DataFrame(rows)


def below_whisker(group):
    """The species under the box plot's lower whisker, worst first: the ones the figure names."""
    q1, q3 = group["f1"].quantile([0.25, 0.75])
    return group[group["f1"] < q1 - 1.5 * (q3 - q1)].sort_values("f1")


def draw_groups(ax, table, low: float, high: float) -> None:
    """Both groups on one part of the axis, naming only the species that fall in it."""
    import numpy as np

    for at, (seen, _, colour) in enumerate(GROUPS):
        group = table[table["seen_in_training"] == seen].sort_values("f1")
        ax.boxplot(group["f1"], positions=[at], widths=0.5, patch_artist=True, showfliers=False,
                   boxprops={"facecolor": colour, "alpha": 0.55, "linewidth": 0.8},
                   medianprops={"color": "black", "linewidth": 1.4}, whiskerprops={"linewidth": 0.8},
                   capprops={"linewidth": 0.8})
        # Neighbours in F1 go to different columns, so they do not hide each other and nothing is random.
        shift = ((np.arange(len(group)) * 3) % 7 - 3) * 0.06
        archaeon = group["species"].isin(ARCHAEA).to_numpy()
        here = group["f1"].between(low, high, inclusive="left").to_numpy()  # or the split cuts a marker in two
        for mask, marker, face in ((here & ~archaeon, "o", "#333333"), (here & archaeon, "D", "white")):
            ax.scatter(at + shift[mask], group["f1"][mask], s=13, marker=marker, facecolor=face,
                       edgecolor="#333333", linewidth=0.7, alpha=0.8, zorder=3, clip_on=False,
                       label="Archaeon" if marker == "D" and mask.any() else None)
        for (_, row), dx in zip(below_whisker(group).iterrows(), shift):  # both start at the worst
            if low <= row["f1"] < high:
                ax.annotate(row["species"].replace("_", " "), (at + dx, row["f1"]), xytext=(5, 0),
                            textcoords="offset points", va="center", fontsize=7, style="italic",
                            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6})
    ax.set_xlim(-0.5, len(GROUPS) - 0.25)
    ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.set_axisbelow(True)


def archaeon_key(fig, axes) -> bool:
    """Draw the archaeon marker's key outside the axes. Returns whether one was drawn.

    Inside the axes a lone marker with nothing plotted around it reads as one more species, which
    is what round-1 comment m15 reported; ``outside`` hands the placement to the constrained layout.
    """
    for ax in axes:
        handles, names = ax.get_legend_handles_labels()
        if handles:
            fig.legend(handles[:1], names[:1], loc="outside lower right",
                       handletextpad=0.1, frameon=False)
            return True
    return False


def figure_groups(table, out: Path, source: Path, venue: str) -> Path:
    fig, (top, bottom) = ps.figure(width="onehalf", height=0.85, venue=venue, nrows=2, sharex=True,
                                   gridspec_kw={"height_ratios": (2.2, 1)})
    draw_groups(top, table, SPLIT, 2)
    draw_groups(bottom, table, 0, SPLIT)
    top.set_ylim(SPLIT, 1.005)
    top.set_yticks([0.90, 0.92, 0.94, 0.96, 0.98, 1.00])
    bottom.set_ylim(0, SPLIT)
    bottom.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    top.spines["bottom"].set_visible(False)
    top.tick_params(axis="x", length=0)
    slash = {"marker": [(-1, -0.6), (1, 0.6)], "markersize": 7, "linestyle": "none", "color": "black",
             "markeredgewidth": 0.8, "clip_on": False}
    top.plot([0], [0], transform=top.transAxes, **slash)
    bottom.plot([0], [1], transform=bottom.transAxes, **slash)
    sizes = table["seen_in_training"].value_counts()
    bottom.set_xticks(range(len(GROUPS)),
                      [f"{name} in training\n(n = {sizes[seen]})" for seen, name, _ in GROUPS])
    fig.supylabel("F1-score", fontsize=top.yaxis.label.get_size())
    if table["species"].isin(ARCHAEA).any():
        archaeon_key(fig, (top, bottom))
    return ps.save(fig, out / "fig_seen_unseen_f1.pdf", data=[str(source)],
                   rows=f"{len(table)} species", also=["png"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, help="run scored by step 7 (default: the newest full one)")
    parser.add_argument("--out", type=Path, help="where to write (default: <run>/s20_seen_unseen_figure)")
    parser.add_argument("--venue", default="default", choices=sorted(ps.VENUES),
                        help="journal, for the column width")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, "external validation, species seen and unseen in training")

    import matplotlib
    matplotlib.use("Agg")  # no display on a training machine or over SSH

    run = args.run
    if run is None:
        runs = finished_runs("full")
        if not runs:
            raise SystemExit("no finished full run; name one with --run")
        run = runs[0]
    source = need_file(run / "s07_validate_external" / "external_validation.csv", "step 7 writes it")
    table = load_scores(source)
    summary = summarise(table)
    out = args.out or step_dir(run, __file__)
    out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out / "seen_unseen_f1.csv", index=False)
    path = figure_groups(table, out, source, args.venue)

    for (seen, name, _), row in zip(GROUPS, summary.itertuples()):
        print(f"   {name:>6}: {row.species} species ({row.archaea} archaea) | F1 median {row.f1_median:.4f}, "
              f"quartiles {row.f1_q1:.4f} to {row.f1_q3:.4f}, mean {row.f1_mean:.4f}")
        for low in below_whisker(table[table["seen_in_training"] == seen]).itertuples():
            print(f"           below the whisker: {low.species} {low.f1:.4f}")
    print(f"   Mann-Whitney U = {summary['mann_whitney_u'][0]:g}, two-sided p = {summary['p_two_sided'][0]:.4f}")
    print(f"   {path}  (+ .png, + .prov.json)\n   {out / 'seen_unseen_f1.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
