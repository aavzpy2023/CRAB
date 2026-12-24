"""Step 11 — draw the paper's SHAP figures from what step 10 computed.

Separate from step 10 on purpose: computing the SHAP values takes a pass over the whole training
partition, while redrawing a figure at another journal's column width must be instant. This step
recomputes nothing. It reads ``runs/shap/<run name>/`` and writes three figures, each a figure of the
manuscript in its own right:

- **A, importance**: mean |SHAP| per trinucleotide, with the 95 % confidence interval of that mean.
- **B, summary**: the per-sequence distribution of SHAP values, so panel A's means are shown with
  the spread they summarise.
- **C, dependence**: three panels, one per top trinucleotide, each coloured by the trinucleotide
  SHAP found to interact with it most strongly. No letters are drawn on these three: whatever
  places the figure writes them, and two sets of letters on one figure contradict each other.

and a fourth, ``overview``, which is the same three in one image — A and B across the top, C's
panels across the foot — for a manuscript that places one float instead of three. That one carries
the letters A, B and C, since nothing outside it can letter a panel of a composite.

They are drawn at the journal's physical column width, in vector PDF with embedded TrueType fonts,
and the red/blue of SHAP's own plots is replaced by a blue-to-orange scale that stays readable under
the common colour-vision deficiencies and in grayscale.

Every figure is saved with a ``.prov.json`` beside it recording the files it was drawn from and
their SHA-256, so a reviewer can tie each figure to the run that produced it, and with the CSV of
the numbers it plots, which is what the manuscript quotes instead of a value read off an axis.

Run it from ``backend/``::

    python -m app.training.s11_shap_figures --run app/training/runs/balanced_fit_20261222_1843
    python -m app.training.s11_shap_figures --venue gdocs      # the same figures for a document
    python -m app.training.s11_shap_figures --palette all      # one set per colour scale

Everything lands under ``app/training/figures/<run name>/``, so the path says which run a figure
describes, and a second run never overwrites the first.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path

try:
    from app.training.modules import paper_style as ps
    from app.training.modules.steps import banner, need_file, require_backend_cwd, step_dir
    from app.training.s10_shap import (EXPLAINABLE, need_interpret_packages, newest_run,
                                       rows_of_the_fit, shap_folder)
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s11_shap_figures\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s11"

#: Scales offered for the colour, which carries one trinucleotide's frequency from low to high.
#: That is a sequential quantity with no meaningful middle, so the sequential maps come first:
#: both are perceptually uniform and monotonic in lightness, which is what makes them readable
#: under the colour-vision deficiencies and in grayscale. The other two are offered because a
#: figure sometimes has to match one already published.
PALETTES = {
    "cividis": "cividis",  # built for colour-vision deficiency; blue to yellow
    "viridis": "viridis",  # the same ordering, more saturated
    "okabe": ("#0072B2", "#D9D9D9", "#E69F00"),  # diverging, Okabe-Ito blue to orange
    "shap": ("#008BFB", "#B23AEE", "#FF0051"),  # SHAP's own blue-violet-red, for an existing figure
}
DEFAULT_PALETTE = "viridis"

#: The unit of every SHAP axis. TreeExplainer decomposes the booster's raw margin, which for a
#: binary objective is the natural log-odds, before the sigmoid turns it into a probability. The
#: axis would otherwise be a bare number that a reader can only guess at: measured on the
#: definitive run, the per-sequence SHAP values sum to that margin, so the unit is not assumed.
UNIT = "log-odds"

#: Figures A and B go side by side in the manuscript, so they are drawn at one height and at
#: widths that add up to the double column, leaving a gutter between them. Keeping the sum under
#: the column is what lets them be placed unscaled: a figure shrunk to fit takes its fonts down
#: with it, and 8 pt scaled to 0.9 is below what a journal accepts.
PAIR_WIDTHS = (0.39, 0.58)  # of the double column: figure A, then figure B


def pair_height(max_display: int) -> float:
    """The height both A and B are drawn at, so their rows line up when placed side by side."""
    return max(60.0, 4.6 * max_display + 16.0)


def colormap(name: str):
    from matplotlib import colormaps
    from matplotlib.colors import LinearSegmentedColormap

    chosen = PALETTES[name]
    if isinstance(chosen, str):
        return colormaps[chosen]
    return LinearSegmentedColormap.from_list(name, list(chosen))


def house_fonts(fig) -> None:
    """Put SHAP's own figures back to the journal's point sizes.

    SHAP's plotting functions hard-code 11-13 pt and a grey tick colour, which ignores rcParams
    and comes out two or three times too large once the figure is drawn at a column's width.
    Every text artist is reset afterwards, colour bars included: they are axes of the figure too.
    """
    import matplotlib.pyplot as plt

    ticks, labels = plt.rcParams["xtick.labelsize"], plt.rcParams["axes.labelsize"]
    for ax in fig.axes:
        ax.tick_params(labelsize=ticks, labelcolor="black", color="black")
        for text in (ax.xaxis.label, ax.yaxis.label):
            text.set_size(labels)
            text.set_color("black")
        for text in ax.get_xticklabels() + ax.get_yticklabels() + list(ax.texts):
            text.set_fontsize(ticks)
            text.set_color("black")


@contextmanager
def layout_left_to_matplotlib():
    """Stop SHAP's plotting functions from laying the figure out themselves.

    Each of them ends in ``plt.tight_layout()``. In a figure of their own that is what makes room
    for their colour bar, but in a composite it rearranges panels drawn before it, and matplotlib
    refuses it outright on a figure using constrained layout once a colour bar exists.
    """
    import matplotlib.pyplot as plt

    original = plt.tight_layout
    plt.tight_layout = lambda *args, **kwargs: None
    try:
        yield
    finally:
        plt.tight_layout = original


def rasterize_points(fig) -> None:
    """Rasterize the point clouds, keeping text and axes vector.

    Tens of thousands of overlapping markers as vector paths make a PDF that some viewers and
    some typesetting systems will not render. The text, which is what has to stay sharp and
    searchable, is untouched.
    """
    for ax in fig.axes:
        for collection in ax.collections:
            collection.set_rasterized(True)


def load_shap(run: Path):
    """``(values, X, config)`` for a run, with the rows of the values and of X aligned.

    The values carry the table index they were computed on, so X is reindexed onto them rather
    than assumed to be in the same order: a figure drawn from mismatched rows would be silently
    wrong, which is the one failure no amount of styling would reveal.
    """
    import json

    import numpy as np

    folder = need_file(shap_folder(run) / "shap_values.npz",
                       f"run {run.name} has no SHAP values; run step 10 first").parent
    stored = np.load(folder / "shap_values.npz", allow_pickle=False)
    values, columns, rows = stored["values"], [str(c) for c in stored["columns"]], stored["rows"]
    config = json.loads((folder / "shap_config.json").read_text(encoding="utf-8"))

    X, _ = rows_of_the_fit(run, None, config.get("partition", "train"))
    X = X.loc[rows, columns]
    if len(X) != len(values):
        raise SystemExit(f"{len(values)} SHAP rows against {len(X)} table rows: rerun step 10")
    return values, X, config


def output_folder(run: Path, venue: str, base: Path = None) -> Path:
    """Where one run's figures go: ``<run>/s11_shap_figures``, plus ``/<venue>`` off the default.

    Inside the run, so that one timestamped folder holds everything that run produced and drawing a
    second run never overwrites the first. A venue other than the default keeps its own subfolder
    because the same figures at another width are a second rendering, not a replacement: the
    manuscript circulated as a document and the journal's submission may need both at once.
    ``base`` overrides the location for ``--out``, keeping the venue rule.
    """
    folder = base if base is not None else step_dir(run, __file__)
    return folder if venue == "default" else folder / venue


def table_a(values, X, out: Path) -> Path:
    """The numbers behind figure A, for quoting in the text: every feature, not only the drawn ones.

    The figure shows the top twenty; a sentence may need the rank of one that is not among them,
    and a reviewer may ask for the whole ranking. Both come from here rather than from the npz.
    """
    import numpy as np
    import pandas as pd

    absolute = np.abs(values)
    mean = absolute.mean(axis=0)
    halfwidth = 1.96 * absolute.std(axis=0, ddof=1) / np.sqrt(len(absolute))
    table = pd.DataFrame({
        "trinucleotide": list(X.columns),
        "mean_abs_shap": mean,
        "ci95_low": mean - halfwidth,
        "ci95_high": mean + halfwidth,
        "mean_shap": values.mean(axis=0),  # signed: which way the feature pushes on average
        "n_sequences": len(values),
    }).sort_values("mean_abs_shap", ascending=False)
    table.insert(0, "rank", range(1, len(table) + 1))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "fig_shap_importance.csv"
    table.to_csv(path, index=False)
    return path


def table_c(values, X, out: Path, config) -> Path:
    """Every point of figure C, one row per sequence and panel, so the panels can be re-read.

    Long rather than wide: a column per panel would not say which partner each belongs to, and
    the partner is what the manuscript has to name.
    """
    import pandas as pd

    features = list(config["top_features"])
    partners = config["interaction_partners"]
    columns = list(X.columns)
    frames = []
    for feature in features:
        partner = partners[feature]
        frames.append(pd.DataFrame({
            "panel": feature,
            "sequence_row": X.index,
            "frequency": X[feature].to_numpy(),
            "shap_value": values[:, columns.index(feature)],
            "partner": partner,
            "partner_frequency": X[partner].to_numpy(),
        }))
    out.mkdir(parents=True, exist_ok=True)
    path = out / "fig_shap_dependence.csv"
    pd.concat(frames, ignore_index=True).to_csv(path, index=False)
    return path


def draw_a(ax, values, X, max_display: int, palette: str) -> int:
    """Mean |SHAP| per trinucleotide on ``ax``, with the 95 % CI of the mean. Returns the bars drawn.

    The interval is drawn even though at tens of thousands of sequences it is narrower than the
    bar edge: a bar chart of means with no interval at all reads as a claim that the mean is
    exact, and the caption has to be able to say what the interval is rather than why there is none.
    """
    import numpy as np

    absolute = np.abs(values)
    mean = absolute.mean(axis=0)
    halfwidth = 1.96 * absolute.std(axis=0, ddof=1) / np.sqrt(len(absolute))
    order = np.argsort(mean)[::-1][:max_display][::-1]  # smallest first: bars read upward

    y = np.arange(len(order))
    ax.barh(y, mean[order], xerr=halfwidth[order], color=colormap(palette)(0.35), height=0.72)
    ax.set_yticks(y, [X.columns[i] for i in order])
    ax.set_xlabel(f"mean |SHAP value| ({UNIT})")
    ax.set_ylabel("trinucleotide")
    ax.grid(axis="x")
    ax.set_axisbelow(True)
    return len(order)


def draw_b(ax, values, X, max_display: int, palette: str) -> None:
    """The beeswarm on ``ax``: every sequence's SHAP value per trinucleotide, coloured by frequency.

    ``shap.summary_plot`` takes no axes and draws on whatever pyplot's current axes is, so ``ax``
    is made current first; its colour bar then takes its space out of ``ax`` and no other panel.
    """
    import matplotlib.pyplot as plt
    import shap

    plt.sca(ax)
    # plot_size=None stops SHAP resizing the figure, which would undo the journal's column width.
    shap.summary_plot(values, X, show=False, plot_size=None, color_bar=True,
                      cmap=colormap(palette), max_display=max_display)
    ax.set_xlabel(f"SHAP value (impact on the model output, {UNIT})")
    ax.set_ylabel("trinucleotide")


def draw_c(axes, values, X, config, palette: str) -> list:
    """One dependence panel per top trinucleotide, coloured by its strongest interaction partner."""
    import shap

    features = list(config["top_features"])
    partners = config["interaction_partners"]
    for ax, feature in zip(axes, features):
        shap.dependence_plot(feature, values, X, interaction_index=partners[feature],
                             ax=ax, show=False, cmap=colormap(palette), dot_size=2, alpha=0.5)
        ax.set_xlabel(f"{feature} frequency")
        ax.set_ylabel(f"SHAP value for {feature} ({UNIT})")
    return features


def figure_a(values, X, out: Path, sources, max_display: int, venue: str,
             palette: str = DEFAULT_PALETTE) -> Path:
    """Figure A on its own, at its share of the double column."""
    width = ps.width_mm("double", venue)[0] * PAIR_WIDTHS[0]
    fig, ax = ps.figure(width=width, height_mm=pair_height(max_display), venue=venue)
    shown = draw_a(ax, values, X, max_display, palette)
    return ps.save(fig, out / "fig_shap_importance.pdf", data=sources,
                   rows=f"{len(values):,} sequences, {shown} of {values.shape[1]} features",
                   extra={"palette": palette, "unit": UNIT}, also=["png"])


def figure_b(values, X, out: Path, sources, max_display: int, venue: str, palette: str) -> Path:
    """Figure B on its own, at the share of the column that leaves room for A beside it."""
    width = ps.width_mm("double", venue)[0] * PAIR_WIDTHS[1]
    fig, ax = ps.figure(width=width, height_mm=pair_height(max_display), venue=venue,
                        constrained=False)
    draw_b(ax, values, X, max_display, palette)
    house_fonts(fig)
    rasterize_points(fig)
    fig.tight_layout()
    return ps.save(fig, out / "fig_shap_summary.pdf", data=sources,
                   rows=f"{len(values):,} sequences, {max_display} of {values.shape[1]} features",
                   extra={"palette": palette, "unit": UNIT}, also=["png"])


def figure_c(values, X, out: Path, sources, config, venue: str, palette: str) -> Path:
    """Figure C on its own: the dependence panels across the double column."""
    fig, axes = ps.figure(width="double", height_mm=70.0, venue=venue,
                          ncols=len(config["top_features"]), constrained=False)
    features = draw_c(list(axes), values, X, config, palette)
    house_fonts(fig)
    rasterize_points(fig)
    # No panel letters: the document that places the figure writes (a), (b), (c) beside it, and
    # two sets of letters on one figure contradict each other as soon as one is renumbered.
    fig.tight_layout()
    return ps.save(fig, out / "fig_shap_dependence.pdf", data=sources,
                   rows=f"{len(values):,} sequences; panels {', '.join(features)}",
                   extra={"interaction_partners": config["interaction_partners"],
                          "palette": palette, "unit": UNIT}, also=["png"])


def figure_abc(values, X, out: Path, sources, config, max_display: int, venue: str,
               palette: str) -> Path:
    """A, B and C as one figure: the pair across the top, the dependence panels across the foot.

    The same numbers as the three separate figures, for a manuscript that places one float instead
    of three. Here the letters are drawn, and the whole bottom row is C: the three dependence
    panels are one panel of this figure, not three.
    """
    import matplotlib.pyplot as plt

    top_mm, foot_mm = pair_height(max_display), 70.0
    # Constrained layout, not tight: tight layout cannot space the columns of a nested gridspec,
    # and left the colour bar of one dependence panel on top of the next panel's label.
    fig, rows = ps.figure(width="double", height_mm=top_mm + foot_mm, venue=venue, nrows=2,
                          gridspec_kw={"height_ratios": (top_mm, foot_mm)})
    grid = rows[0].get_gridspec()
    for row in rows:
        row.remove()  # the rows exist only to be split, into two panels and into three
    top = grid[0].subgridspec(1, 2, width_ratios=PAIR_WIDTHS)
    foot = grid[1].subgridspec(1, len(config["top_features"]))
    pair = [fig.add_subplot(cell) for cell in top]
    panels = [fig.add_subplot(cell) for cell in foot]

    with layout_left_to_matplotlib():
        shown = draw_a(pair[0], values, X, max_display, palette)
        draw_b(pair[1], values, X, max_display, palette)
        features = draw_c(panels, values, X, config, palette)
    house_fonts(fig)
    rasterize_points(fig)
    # A title, not the usual text above the axes: constrained layout reserves room for a title,
    # while a text at y > 1 is clipped by a figure saved at an exact physical size.
    for ax, letter in zip((*pair, panels[0]), "ABC"):
        ax.set_title(f"({letter})", loc="left", fontweight="bold",
                     fontsize=plt.rcParams["axes.labelsize"])
    return ps.save(fig, out / "fig_shap_overview.pdf", data=sources,
                   rows=f"{len(values):,} sequences; A and B show {shown} of {values.shape[1]} "
                        f"features, C the panels {', '.join(features)}",
                   extra={"interaction_partners": config["interaction_partners"],
                          "palette": palette, "unit": UNIT}, also=["png"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", help="run whose SHAP output to draw from (default: the newest)")
    parser.add_argument("--out", default=None, help="where to write (default: <run>/s11_shap_figures)")
    parser.add_argument("--venue", default="default", choices=sorted(ps.VENUES),
                        help="journal, for the column width (default: 85 mm single column)")
    parser.add_argument("--max-display", type=int, default=20,
                        help="trinucleotides shown in figures A and B (default 20 of 64)")
    parser.add_argument("--palette", default=DEFAULT_PALETTE, choices=[*sorted(PALETTES), "all"],
                        help=f"colour scale for the feature values (default {DEFAULT_PALETTE}); "
                             "'all' draws every one into <run>/s11_shap_figures/palettes/<name>/ to compare")
    parser.add_argument("--only", choices=("a", "b", "c", "abc"),
                        help="draw one figure instead of all four ('abc' is the combined one)")
    args = parser.parse_args(argv)

    require_backend_cwd()
    need_interpret_packages(("shap", "matplotlib"), "Step 11")
    banner(STEP, "SHAP figures for the paper")

    import matplotlib
    matplotlib.use("Agg")  # no display on a training machine or over SSH

    run = Path(args.run) if args.run else newest_run()
    values, X, config = load_shap(run)
    if config.get("model") not in EXPLAINABLE:
        raise SystemExit(f"{shap_folder(run)} was written for {config.get('model')}, "
                         "which has no figures here")
    out = output_folder(run, args.venue, Path(args.out) if args.out else None)
    sources = [str(shap_folder(run) / "shap_values.npz"), str(shap_folder(run) / "shap_config.json")]
    print(f"   {run.name}: {config['model']} on {len(values):,} rows, {values.shape[1]} features")

    # 'all' goes to a folder per palette, never beside the paper's figures: two files of the same
    # name in one folder would leave nobody able to say which colouring the manuscript cites.
    wanted = sorted(PALETTES) if args.palette == "all" else [args.palette]

    drawn = []
    for palette in wanted:
        where = out / "palettes" / palette if args.palette == "all" else out
        if args.only in (None, "a"):
            drawn.append(figure_a(values, X, where, sources, args.max_display, args.venue, palette))
            drawn.append(table_a(values, X, where))
        if args.only in (None, "b"):
            drawn.append(figure_b(values, X, where, sources, args.max_display, args.venue, palette))
        if args.only in (None, "c"):
            drawn.append(figure_c(values, X, where, sources, config, args.venue, palette))
            drawn.append(table_c(values, X, where, config))
        if args.only in (None, "abc"):
            drawn.append(figure_abc(values, X, where, sources, config, args.max_display,
                                    args.venue, palette))

    for path in drawn:
        print(f"   {path}" + ("  (+ .png, + .prov.json)" if path.suffix == ".pdf" else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
