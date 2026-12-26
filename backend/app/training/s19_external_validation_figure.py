"""Step 19: draw the external validation, species by species, for CRAB, CPC2 and CPAT.

F1 as points on one axis and MCC as a heat map, on the same rows, with the sequences each species
contributes between them. It keeps the design of the co-author's figure and takes every value from
the run: CRAB from step 7's ``external_validation.csv``, the other two from step 12's
``external_comparison.csv``. The two tables are joined only if they scored the same sequences of the
same species, because the figure compares the tools and nothing else may differ.

The dot marks the species absent from training, which depends on the model: the full one saw other
species than the balanced one. The dagger marks the archaeon, so the set is not "35 bacteria".

Steps 7 and 12 must have run first, as they do in ``s00_run_all``. Step 12 needs CPAT, R and CPC2 installed; this one does not.

Run it from ``backend/``::

    python -m app.training.s19_external_validation_figure                   # the newest full run
    python -m app.training.s19_external_validation_figure --run app/training/runs/<date>_<time>/full
"""
import argparse
from pathlib import Path

try:
    from app.training.modules import paper_style as ps
    from app.training.modules.steps import banner, finished_runs, need_file, require_backend_cwd, step_dir
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s19_external_validation_figure\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s19"

#: Column order of the heat map, with the colour and marker of each tool: read twice, for grayscale.
TOOLS = {"CRAB": ("#0072B2", "o"), "Popcorn": ("#CC79A7", "D"), "CPC2": ("#009E73", "^"),
         "CPAT": ("#D55E00", "s")}

#: No input of the run says which external species are not bacteria.
ARCHAEA = frozenset({"Nitrosopumilus_maritimus"})

#: Light to dark in one hue, so the order survives grayscale.
MCC_COLOURS = ("#F7F8FC", "#8E9CC9", "#1F3A73")

#: Width of one column of the heat map. At 12.67 mm a cell holds "0.9418" at 7 pt without touching
#: its neighbour; the figure is sized from this, so adding a tool widens the map instead of
#: crowding it, at the cost of the F1 panel beside it.
HEAT_MM_PER_TOOL = 12.67

ROW_MM = 4.1
TOP_MM, BOTTOM_MM = 11.0, 24.0


def drawn_tools(table):
    """The tools this table carries, in the order of ``TOOLS``.

    Popcorn comes from step 31, which needs a checkout this project does not install, so a run
    without it must still produce the figure with the other three rather than fail.
    """
    return {name: style for name, style in TOOLS.items() if f"f1_{name}" in table}


def load_scores(crab_csv: Path, tools_csv: Path, popcorn_csv: Path | None = None):
    """One row per species: its counts, whether training saw it, and ``f1_*`` / ``mcc_*`` per tool."""
    import pandas as pd

    key = ["species", "n_ncRNA", "n_coding"]
    crab = pd.read_csv(crab_csv)
    if crab["seen_in_training"].isna().any():
        raise SystemExit(f"{crab_csv} does not say which species training saw; rerun step 7 with --run")
    others = pd.read_csv(tools_csv)
    table = crab[key + ["seen_in_training"]].assign(
        seen_in_training=crab["seen_in_training"].astype(bool), f1_CRAB=crab["f1"], mcc_CRAB=crab["mcc"])
    if popcorn_csv is not None:
        others = pd.concat([others, pd.read_csv(popcorn_csv)[["tool"] + key + ["f1", "mcc"]]],
                           ignore_index=True)
    for tool in (name for name in TOOLS if name != "CRAB" and (others["tool"] == name).any()):
        scores = others.loc[others["tool"] == tool, key + ["f1", "mcc"]]
        differ = set(map(tuple, crab[key].to_numpy())) ^ set(map(tuple, scores[key].to_numpy()))
        if differ:
            names = sorted({str(row[0]) for row in differ})
            raise SystemExit(f"{tool} and CRAB were not scored on the same sequences: {', '.join(names[:5])}")
        table = table.merge(scores.rename(columns={"f1": f"f1_{tool}", "mcc": f"mcc_{tool}"}),
                            on=key, validate="one_to_one")
    return table.sort_values("species").reset_index(drop=True)


def draw_f1(ax, table) -> None:
    for tool, (colour, marker) in drawn_tools(table).items():
        # CPC2 goes on top: where it ties with CPAT, a triangle leaves the square's corners in sight.
        ax.scatter(table[f"f1_{tool}"], table.index, s=17, color=colour, marker=marker, linewidths=0.4,
                   edgecolors="white", label=tool, zorder=4 if tool == "CPC2" else 3, clip_on=False)
    ax.set(xlim=(-0.03, 1.03), xticks=[0, 0.2, 0.4, 0.6, 0.8, 1], xlabel="F1-score", yticks=table.index)
    ax.tick_params(axis="y", length=0, labelleft=False)
    ax.spines[:].set_visible(True)  # the house style draws only the left and bottom ones
    ax.grid(True)
    ax.set_axisbelow(True)


def draw_species(ax, table, width: float) -> None:
    """The names and counts shared by both panels, placed in millimetres."""
    ax.set_xlim(0, width)
    ax.axis("off")
    for y, row in enumerate(table.itertuples(index=False)):
        base = y + 0.27
        if not row.seen_in_training:
            ax.plot(1.5, y, marker="o", markersize=2.4, color="black", markeredgewidth=0)
        genus, _, epithet = row.species.partition("_")
        unnamed = epithet == "sp"  # "sp." is not a name and is not set in italics
        name = ax.text(4, base, genus if unnamed else f"{genus} {epithet}", style="italic", fontsize=7)
        suffix = (" sp." if unnamed else "") + (" †" if row.species in ARCHAEA else "")
        if suffix:
            ax.annotate(suffix, (1, base), xycoords=(name, "data"), fontsize=7, va="baseline")
        ax.text(width - 14, base, f"{row.n_ncRNA:,}", ha="right", fontsize=7)
        ax.text(width - 3, base, f"{row.n_coding:,}", ha="right", fontsize=7)
    for x, label, align in ((4, "Species", "left"), (width - 14, "ncRNA", "right"), (width - 3, "CDS", "right")):
        ax.text(x, -0.95, label, weight="bold", ha=align)


def draw_mcc(ax, table):
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap

    tools = drawn_tools(table)
    values = table[[f"mcc_{tool}" for tool in tools]].to_numpy()
    # A negative MCC would be drawn as 0; its number is still printed in the cell.
    image = ax.pcolormesh(values, cmap=LinearSegmentedColormap.from_list("mcc", MCC_COLOURS),
                          vmin=0, vmax=1, edgecolors="white", linewidth=0.5)
    for (y, x), value in np.ndenumerate(values):
        ax.text(x + 0.5, y + 0.77, f"{value:.3f}", ha="center", fontsize=7,
                color="white" if value > 0.7 else "black")
    ax.set(xticks=[i + 0.5 for i in range(len(tools))], xticklabels=list(tools), yticks=[])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    return image


def figure_external(table, out: Path, sources, venue: str) -> Path:
    from matplotlib.lines import Line2D

    n = len(table)
    width = ps.width_mm("double", venue)[0]
    height = TOP_MM + n * ROW_MM + BOTTOM_MM
    tools = drawn_tools(table)
    names, heat, edge = 67.0, HEAT_MM_PER_TOOL * len(tools), 3.0
    fig, (f1, species, mcc) = ps.figure(width="double", height_mm=height, venue=venue, ncols=3, constrained=False)

    def place(ax, left, wide, bottom=BOTTOM_MM, high=n * ROW_MM):
        ax.set_position((left / width, bottom / height, wide / width, high / height))

    f1_width = width - names - heat - 2 * edge - 2
    place(f1, edge, f1_width)
    place(species, edge + f1_width + 1, names)
    place(mcc, width - edge - heat, heat)
    f1.set_ylim(n - 0.5, -0.5)
    species.set_ylim(n - 0.5, -0.5)
    mcc.set_ylim(n, 0)

    draw_f1(f1, table)
    draw_species(species, table, names)
    image = draw_mcc(mcc, table)
    for ax, letter, title in ((f1, "A", "F1-score"), (mcc, "B", "MCC")):
        ax.set_title(title, loc="left", weight="bold", pad=5)
        ax.annotate(letter, (0, 1), xytext=(0, 17), xycoords="axes fraction", textcoords="offset points",
                    weight="bold", fontsize=10)

    # Both keys are anchored to the figure and not to an axes: with four tools the first no longer
    # fits inside the F1 panel, which the wider heat map narrows, and it ran off the page and into
    # the second. Two rows at the foot are wide enough whatever the venue's column width.
    notes = [Line2D([], [], marker="o", markersize=2.4, color="black", linestyle="", markeredgewidth=0,
                    label="Species not in the training data")]
    if table["species"].isin(ARCHAEA).any():
        notes.append(Line2D([], [], marker="$†$", markersize=4, color="black", linestyle="",
                            markeredgewidth=0, label="Archaeon"))
    for handles, columns, foot in ((None, len(tools), 6.0), (notes, len(notes), 1.0)):
        key = f1.get_legend_handles_labels()[0] if handles is None else handles
        fig.legend(handles=key, loc="lower left", bbox_to_anchor=(edge / width, foot / height),
                   bbox_transform=fig.transFigure, ncols=columns, borderaxespad=0,
                   handletextpad=0.1, columnspacing=1.2, frameon=False)
    scale = fig.add_axes((0, 0, 1, 1))
    place(scale, width - edge - heat + 2, heat - 4, bottom=BOTTOM_MM - 11, high=2.2)
    fig.colorbar(image, cax=scale, orientation="horizontal", ticks=[0, 0.5, 1]).outline.set_visible(False)

    return ps.save(fig, out / "fig_external_validation.pdf", data=[str(path) for path in sources],
                   rows=f"{n} species, {table['n_ncRNA'].sum():,} ncRNA, {table['n_coding'].sum():,} CDS",
                   also=["png"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, help="run scored by steps 7 and 12 (default: the newest full one)")
    parser.add_argument("--out", type=Path, help="where to write (default: <run>/s19_external_validation_figure)")
    parser.add_argument("--venue", default="default", choices=sorted(ps.VENUES),
                        help="journal, for the column width")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, "external validation, species by species")

    import matplotlib
    matplotlib.use("Agg")  # no display on a training machine or over SSH

    run = args.run
    if run is None:
        runs = finished_runs("full")
        if not runs:
            raise SystemExit("no finished full run; name one with --run")
        run = runs[0]
    sources = [need_file(run / "s07_validate_external" / "external_validation.csv", "step 7 writes it"),
               need_file(run / "s12_compare_tools_cpc2_cpat" / "external_comparison.csv", "step 12 writes it")]
    popcorn = run / "s31_popcorn_comparison" / "popcorn_comparison.csv"
    if popcorn.is_file():
        sources.append(popcorn)
    else:
        print(f"   no {popcorn.name}: drawing three tools. Run step 31 on a machine with Popcorn\n"
              "   to include it, and the caption must then not name it.")
    table = load_scores(*sources)
    out = args.out or step_dir(run, __file__)
    out.mkdir(parents=True, exist_ok=True)
    path = figure_external(table, out, sources, args.venue)

    seen = int(table["seen_in_training"].sum())
    print(f"   {len(table)} species: {seen} in training, {len(table) - seen} not")
    for tool in drawn_tools(table):
        print(f"   {tool:>7}: mean F1 {table[f'f1_{tool}'].mean():.4f} | mean MCC {table[f'mcc_{tool}'].mean():.4f}")
    print(f"   {path}  (+ .png, + .prov.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
