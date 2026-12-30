"""Step 17: draw how the training data were built and used, with the count left by every stage.

The diagram of Results 1: from Ensembl Bacteria through the two CD-HIT-EST passes and the declared
exclusions to the two datasets, and from those to the comparison of algorithms and to CRAB.

**No count is typed here.** The stages before the FASTA come from the reports kept in
``datasets/clustering/`` (step 9 wrote them); everything after comes from the run being drawn. The
step then checks that each stage starts from what the one before it left, and refuses to draw a
chain that does not close, because a diagram whose numbers do not subtract is the first thing a
reviewer finds.

With ``--methodology-figure N`` the two model boxes cite the step of ``s22_methodology_figure`` they
stand for, as it is numbered in the manuscript ("step 4 of Fig. 2"); without it they carry no step
number, because a bare "step 4" names a numbering the manuscript may not use. The step keys are
shared with that module, so inserting a step there renumbers both figures at once: this diagram
shows where the data go, and that one what was done to them.

The counts leave out the archaeal assemblies from the first box on. They were discarded after the
within-species pass, but that pass ran one species at a time, so leaving them out earlier changes no
other number. Methods quotes the totals with them; the same reports hold both.

Run it from ``backend/``::

    python -m app.training.s17_workflow_figure                 # the newest launch
    python -m app.training.s17_workflow_figure --run app/training/runs/<date>_<time>
"""
import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, NamedTuple, Tuple

try:
    from app.training.modules import paper_style as ps
    from app.training.modules.dataset import FEATURE_COLUMNS
    from app.training.modules.pipeline import select_winner
    from app.training.modules.steps import DATA, banner, finished_runs, need_file, require_backend_cwd, step_dir
    from app.training.s22_methodology_figure import number as methodology_step
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s17_workflow_figure\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s17"

#: Class name in the run's files -> (its CD-HIT report, its name in the figure).
CLASSES = {"ncRNA": ("clustering_chain_ncrna.txt", "ncRNA"),
           "coding_protein": ("clustering_chain_coding.txt", "CDS")}

MODEL_NAMES = {"xgboost": "XGBoost", "random_forest": "Random forest", "svm": "SVM"}


class Chain(NamedTuple):
    """Sequences of one class after each stage."""

    retrieved: int
    within_species: int
    across_species: int
    excluded: int
    unreadable: int
    final: int


class Workflow(NamedTuple):
    release_assemblies: int
    assemblies: int
    chains: Dict[str, Chain]
    exclusion: str
    complete: Tuple[int, int, int]  # ncRNA, CDS, species
    balanced: Tuple[int, int, int]
    models: List[str]
    winner: str
    cv_comparison: int
    cv_final: int


def format_exclusion(label: str) -> str:
    """``Bacillus_subtilis_best7613`` -> an italic "B. subtilis", a strain code upright below it.

    The strain code alone ("BEST7613") does not say which species it names, and the species
    name alone would wrongly suggest every assembly of it was excluded, when only this engineered
    strain was (other B. subtilis strains, e.g. BEST195, train the model). The binomial is set in
    italics, as nomenclature requires and as the other figures already do (``style="italic"`` in
    s19/s20); the strain code is not a taxonomic name and stays upright. Matplotlib's mathtext
    toggles in and out of a plain-text string wherever ``$...$`` appears, so one ``ax.text`` call
    can mix the two without a second text object to align.
    """
    genus, species, *strain = label.split("_")
    return fr"$\mathit{{{genus[0]}.\ {species}}}$" + f"\n{'_'.join(strain).upper()}"


def report_rows(path: Path) -> List[Tuple[str, int]]:
    """``(label, count)`` of every counted line of a step 9 report, in order."""
    rows = re.findall(r"^\s*(\S.*?)\s{2,}([\d,]+)\s*$", path.read_text(encoding="utf-8"), re.MULTILINE)
    return [(label, int(count.replace(",", ""))) for label, count in rows]


def read_chain(path: Path) -> Tuple[int, int, int, int]:
    """Input and representatives of the within-species pass, then of the pooled one.

    The report subtotals the archaeal genera and then prints what is left, so the within-species
    figures are the last pair before the pooled report's own.
    """
    rows = report_rows(need_file(path, "written by s09_dataset_summary --clstr"))
    inputs = [n for label, n in rows if label == "input sequences"]
    kept = [n for label, n in rows if label == "representatives kept"]
    if len(inputs) < 2 or len(inputs) != len(kept):
        raise SystemExit(f"{path} does not hold the two CD-HIT passes")
    return inputs[-2], kept[-2], inputs[-1], kept[-1]


def class_totals(phase: Path) -> Tuple[int, int, int]:
    """``(ncRNA, CDS, species)`` a training phase used."""
    import pandas as pd

    counts = pd.read_csv(need_file(phase / "species_counts.csv"))
    return int(counts["n_ncRNA"].sum()), int(counts["n_coding"].sum()), len(counts)


def load_workflow(launch: Path, clustering: Path, species_table: Path) -> Workflow:
    """Collect every count from its file, and refuse a chain that does not close."""
    import pandas as pd

    full, balanced = launch / "full", launch / "balanced_fit"
    config = json.loads(need_file(full / "run_config.json").read_text(encoding="utf-8"))
    comparison = json.loads(need_file(balanced / "run_config.json").read_text(encoding="utf-8"))
    complete, drawn = class_totals(full), class_totals(balanced)
    retrieved = dict(report_rows(need_file(clustering / "assemblies_retrieved.txt")))

    chains = {}
    for name, final in zip(CLASSES, complete[:2]):
        first, within, pooled_input, across = read_chain(clustering / CLASSES[name][0])
        stats = config["parse_stats"][name]
        unreadable = stats["skipped_invalid"] + stats["skipped_short"]
        if within != pooled_input:
            raise SystemExit(f"{name}: the within-species pass left {within:,} sequences, "
                             f"but the pooled pass read {pooled_input:,}")
        if across - stats["skipped_excluded"] - unreadable != final:
            raise SystemExit(f"{name}: {across:,} representatives less {stats['skipped_excluded']:,} excluded "
                             f"and {unreadable:,} unreadable are not the {final:,} the run trained on")
        chains[name] = Chain(first, within, across, stats["skipped_excluded"], unreadable, final)
    if retrieved["sequences"] != chains["ncRNA"].retrieved:
        raise SystemExit(f"assemblies_retrieved.txt counts {retrieved['sequences']:,} ncRNA, "
                         f"the CD-HIT reports {chains['ncRNA'].retrieved:,}")

    labels = config["provenance"].get("excluded_assemblies", {}).get("labels", [])
    with open(need_file(species_table), encoding="utf-8") as handle:
        release = sum(1 for line in handle if line.strip() and not line.startswith("#"))
    return Workflow(
        release_assemblies=release, assemblies=retrieved["genome assemblies"], chains=chains,
        exclusion=format_exclusion(labels[0]) if len(labels) == 1 else "excluded assemblies",
        complete=complete, balanced=drawn,
        models=[MODEL_NAMES[m] for m in pd.read_csv(balanced / "results.csv")["model"]],
        winner=MODEL_NAMES[str(select_winner(balanced)["model"])],
        cv_comparison=comparison["cv"], cv_final=config["cv"])


def draw(ax, flow: Workflow, width: float, height: float, cites: str = "") -> None:
    """The diagram in millimetres, so that every box is laid out at its printed size.

    ``cites`` is the methodology figure's number in the manuscript, which turns the two model boxes'
    step tags into "step 4 of Fig. 2"; left out, they read "step 4" and the caption has to say which
    figure numbers the steps.
    """
    from matplotlib.patches import FancyBboxPatch

    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    gap, columns = 5.0, 6
    left = 4.0  # room for the line that takes the assemblies down to the CDS row
    box_w = (width - left - 0.6 - gap * (columns - 1)) / columns
    x = [left + i * (box_w + gap) for i in range(columns)]
    top_h, row_h = 12.0, 23.0
    row_y = {"ncRNA": 21.0, "coding_protein": 21.0 + row_h + 8.0}
    line = {"color": "0.3", "linewidth": 0.7}

    def box(x0, y0, w, h, title, number, note="", fill="white", edge=0.7):
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    facecolor=fill, edgecolor="0.3", linewidth=edge))
        middle = x0 + w / 2
        ax.text(middle, y0 + 1.6, title, ha="center", va="top", fontsize=7, linespacing=1.15)
        ax.text(middle, y0 + h * 0.56, number, ha="center", va="center", fontsize=8.5, weight="bold")
        # A note of 3+ lines (an exclusion that spans two of them, plus another reason) would
        # otherwise climb high enough to overlap the bold count above it.
        cramped = note.count("\n") >= 2
        ax.text(middle, y0 + h - 1.6, note, ha="center", va="bottom",
                fontsize=6 if cramped else 7, linespacing=1.0 if cramped else 1.15)

    def path(*points, head=True):
        for (x0, y0), (x1, y1) in zip(points[:-2], points[1:-1]):
            ax.plot([x0, x1], [y0, y1], solid_capstyle="round", **line)
        (x0, y0), (x1, y1) = points[-2:]
        if head:
            ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "-|>", "mutation_scale": 6,
                                                            "shrinkA": 0, "shrinkB": 0, **line})
        else:
            ax.plot([x0, x1], [y0, y1], solid_capstyle="round", **line)

    top_w = x[3] + box_w - x[0]
    ax.add_patch(FancyBboxPatch((x[0], 1), top_w, top_h, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor="white", edgecolor="0.3", linewidth=0.7))
    ax.text(x[0] + top_w / 2, 1 + top_h * 0.3, f"Ensembl Bacteria, Release 62: {flow.release_assemblies:,} "
            "genome assemblies", ha="center", va="center", fontsize=7)
    ax.text(x[0] + top_w / 2, 1 + top_h * 0.7, f"{flow.assemblies:,} bacterial assemblies with ≥100 ncRNA",
            ha="center", va="center", fontsize=8.5, weight="bold")

    middle = {name: y + row_h / 2 for name, y in row_y.items()}
    for name, y in row_y.items():
        chain, label = flow.chains[name], CLASSES[name][1]
        removed = [f"−{chain.excluded:,} {flow.exclusion}"] if chain.excluded else []
        removed += [f"−{chain.unreadable:,} ambiguous"] if chain.unreadable else []
        stages = ((f"{label}\nretrieved", chain.retrieved, ""),
                  ("CD-HIT-EST\nwithin species", chain.within_species, "90% identity"),
                  ("CD-HIT-EST\nacross species", chain.across_species, "90% identity"),
                  (f"{label} after\nexclusions", chain.final, "\n".join(removed)))
        for i, (title, number, note) in enumerate(stages):
            box(x[i], y, box_w, row_h, title, f"{number:,}", note)
            if i:
                path((x[i - 1] + box_w, middle[name]), (x[i], middle[name]))

    top, bottom = middle["ncRNA"], middle["coding_protein"]
    path((x[0] + box_w / 2, 1 + top_h), (x[0] + box_w / 2, row_y["ncRNA"]))
    path((x[0], 1 + top_h / 2), (0.6, 1 + top_h / 2), (0.6, bottom), (x[0], bottom))

    bus = x[4] - gap / 2
    for y in (top, bottom):
        path((x[3] + box_w, y), (bus, y), head=False)
        path((bus, y), (x[4], y))
    path((bus, top), (bus, bottom), head=False)

    # Right-aligned: centred over the two columns, it ran off the page at the narrower gdocs width.
    ax.text(x[5] + box_w, row_y["ncRNA"] - 1.8, f"{len(FEATURE_COLUMNS)} trinucleotide frequencies "
            "per sequence", ha="right", va="bottom", fontsize=7)
    n_nc, n_cds, n_species = flow.balanced
    grey = "0.93"
    box(x[4], row_y["ncRNA"], box_w, row_h, "Balanced dataset\n(random CDS)", f"{n_nc + n_cds:,}",
        f"1:1\n{n_species:,} species", grey)
    n_nc, n_cds, n_species = flow.complete
    box(x[4], row_y["coding_protein"], box_w, row_h, "Complete\ndataset", f"{n_nc + n_cds:,}",
        f"1:{n_cds / n_nc:.1f}\n{n_species:,} species", grey)

    def model(y, title, body, cv, edge, stage):
        ax.add_patch(FancyBboxPatch((x[5], y), box_w, row_h, boxstyle="round,pad=0,rounding_size=1.2",
                                    facecolor="white", edgecolor="0.3", linewidth=edge))
        ax.text(x[5] + box_w / 2, y + 1.6, title, ha="center", va="top", fontsize=7, weight="bold")
        ax.text(x[5] + box_w / 2, y + 5.6, body, ha="center", va="top", fontsize=7, linespacing=1.15)
        # Only when asked: a bare "step 4" names a numbering the manuscript may not use, and the
        # user's figures carry no step numbers (2026-12-25).
        if cites:
            ax.text(x[5] + box_w / 2, y + row_h - 5.4, f"step {methodology_step(stage)}{cites}",
                    ha="center", va="bottom", fontsize=6.5, color="0.35", style="italic")
        ax.text(x[5] + box_w / 2, y + row_h - 1.6, f"{cv}-fold grouped CV", ha="center", va="bottom", fontsize=7)

    model(row_y["ncRNA"], "Comparison", "\n".join(flow.models), flow.cv_comparison, 0.7, "selection")
    model(row_y["coding_protein"], "CRAB classifier", flow.winner, flow.cv_final, 1.4, "final")
    for y in (top, bottom):
        path((x[4] + box_w, y), (x[5], y))
    down = x[5] + box_w / 2
    path((down, row_y["ncRNA"] + row_h), (down, row_y["coding_protein"]))
    ax.text(down - 1.2, (row_y["ncRNA"] + row_h + row_y["coding_protein"]) / 2, "selected", ha="right",
            va="center", fontsize=7)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", help="launch folder holding full/ and balanced_fit/ (default: the newest)")
    parser.add_argument("--clustering", default=str(DATA / "clustering"), help="folder of the CD-HIT reports")
    parser.add_argument("--species-table", default=str(DATA / "species_EnsemblBacteria.txt"))
    parser.add_argument("--out", help="where to write (default: <run>/full/s17_workflow_figure)")
    parser.add_argument("--venue", default="default", choices=sorted(ps.VENUES),
                        help="journal, for the column width")
    parser.add_argument("--methodology-figure", default="",
                        help="its number in the manuscript, so the step tags read 'step 4 of Fig. 2'")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, "workflow of the training data")

    import matplotlib
    matplotlib.use("Agg")  # no display on a training machine or over SSH

    if args.run:
        launch = Path(args.run)
    else:
        runs = finished_runs("full")
        if not runs:
            raise SystemExit("no finished full run; name its launch folder with --run")
        launch = runs[0].parent
    clustering, species_table = Path(args.clustering), Path(args.species_table)
    flow = load_workflow(launch, clustering, species_table)

    out = Path(args.out) if args.out else step_dir(launch / "full", __file__)
    width, height = ps.width_mm("double", args.venue)[0], 76.0
    fig, ax = ps.figure(width="double", height_mm=height, venue=args.venue, constrained=False)
    ax.set_position((0, 0, 1, 1))
    draw(ax, flow, width, height, f" of Fig. {args.methodology_figure}" if args.methodology_figure else "")
    sources = [clustering / "assemblies_retrieved.txt", *(clustering / report for report, _ in CLASSES.values()),
               species_table, *(launch / phase / name for phase in ("full", "balanced_fit")
                                for name in ("run_config.json", "species_counts.csv")),
               launch / "balanced_fit" / "results.csv"]
    path = ps.save(fig, out / "fig_workflow.pdf", data=[str(p) for p in sources],
                   rows="every count of the diagram; see load_workflow", also=["png"])
    for name, chain in flow.chains.items():
        print(f"   {CLASSES[name][1]:>6}: " + " -> ".join(
            f"{n:,}" for n in (chain.retrieved, chain.within_species, chain.across_species, chain.final)))
    print(f"   {path}  (+ .png, + .prov.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
