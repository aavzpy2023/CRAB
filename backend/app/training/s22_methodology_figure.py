"""Step 22: draw the protocol as six numbered steps, from the data to the interpretation.

The methodology figure: what was done, in order, with the settings each step used. It is the
companion of ``s17_workflow_figure``, which draws the same study as a flow of DATA; this one draws it
as a flow of PROCEDURE, which is where the hyper-parameter search, the decision threshold and the
choice of algorithm live (user request, 2026-12-24). The two are tied together: the workflow figure
prints "step 4" and "step 5" under the boxes this figure numbers, so a reader moves between them.

**No setting is typed here.** Every figure, cutoff and count comes from the launch's own
``run_config.json`` and ``results.csv``, and the step refuses to draw when the two phases do not
describe one protocol: a different seed, a different number of folds or a different split in phase 1
and phase 2 would mean the comparison and the deployed model were not obtained the same way, and
that is the one claim this figure makes.

The last box names what the model was put through and carries no count, because each of those
validations has a figure or a table of its own; a count repeated here would be a second place to keep
it right.

Run it from ``backend/``::

    python -m app.training.s22_methodology_figure                 # the newest launch
    python -m app.training.s22_methodology_figure --run app/training/runs/<date>_<time>
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, NamedTuple

try:
    from app.training.modules import paper_style as ps
    from app.training.modules.dataset import FEATURE_COLUMNS
    from app.training.modules.pipeline import select_winner
    from app.training.modules.steps import banner, finished_runs, need_file, require_backend_cwd, step_dir
except ModuleNotFoundError as exc:  # most likely launched as a file instead of with -m
    if exc.name != "app":
        raise
    raise SystemExit(
        "Run this as a module from backend/, not as a file:\n"
        "    python -m app.training.s22_methodology_figure\n"
        "Running the file itself puts app/training/ on the import path instead of backend/, so\n"
        "the app package cannot be found. To be asked instead: python -m app.training.run"
    ) from exc

STEP = "s22"

MODEL_NAMES = {"xgboost": "XGBoost", "random_forest": "Random forest", "svm": "SVM"}

#: The steps, in the order they are drawn and numbered. Another figure cites them by key, so a step
#: inserted here renumbers both figures at once instead of leaving one of them stale.
STAGES = ("data", "search", "threshold", "selection", "final", "validation")

#: What the final model was put through, in the order of the sections that report it. Named, not
#: counted: every one of them has its own figure or table carrying the numbers.
VALIDATIONS = ("held-out test partition", "external species set,\nagainst CPAT and CPC2",
               "human transfer · Rfam set", "SHAP on the training rows")

#: The same protocol as a reader meets it first: what is done, in order, with no counts and no step
#: numbers (the user, 2026-12-25).
#:
#: The labels name the work, never the sections that report it, because those are still being
#: renumbered and renamed: a figure that mirrored them would go stale on the next pass through the
#: manuscript. The detailed figure beside it carries every value.
OVERVIEW = ("Dataset construction", "Hyper-parameter search", "Model comparison\nand selection",
            "Final model (CRAB)", "External validation", "Interpretation")

#: Which overview box names the algorithms. Comparing them under one protocol is the paper's
#: contribution, and they are read from the run, so saying so costs no detail and cannot go stale.
OVERVIEW_MODELS = 2


def number(stage: str) -> int:
    """The number this figure gives a step, counted from one; see ``STAGES``."""
    return STAGES.index(stage) + 1


class Protocol(NamedTuple):
    balanced: int          # sequences of the balanced dataset
    complete: int          # sequences of the complete one
    ratio: float           # coding per ncRNA in the complete dataset
    species: int
    features: int
    test_share: float
    seed: int
    folds: int
    scoring: str
    cv_f1: Dict[str, float]
    winner: str
    pos_weight: float
    cutoff: float


def phase_config(phase: Path) -> dict:
    return json.loads(need_file(phase / "run_config.json").read_text(encoding="utf-8"))


def sequences(config: dict) -> int:
    return int(config["n_train"]) + int(config["n_test"])


def class_ratio(config: dict) -> float:
    """Coding sequences per ncRNA over the whole phase, both partitions together."""
    counts = {int(label): sum(int(config[part][str(label)]) for part in ("train_class_counts",
                                                                        "test_class_counts"))
              for label in (0, 1)}
    return counts[0] / counts[1]


def load_protocol(launch: Path) -> Protocol:
    """Read the protocol from the launch, and refuse a launch whose two phases disagree."""
    import pandas as pd

    full, balanced = launch / "full", launch / "balanced_fit"
    config, comparison = phase_config(full), phase_config(balanced)
    for setting in ("seed", "cv", "test_size", "scoring", "stratify", "grouped_split"):
        if config[setting] != comparison[setting]:
            raise SystemExit(f"{STEP}: phase 1 used {setting} {comparison[setting]!r} and phase 2 "
                             f"{config[setting]!r}; the comparison and the deployed model would not "
                             "have been obtained the same way, which is what this figure claims")

    results = pd.read_csv(need_file(balanced / "results.csv"))
    final = pd.read_csv(need_file(full / "results.csv"))
    winner = str(select_winner(balanced)["model"])
    trained = [str(name) for name in final["model"]]
    if trained != [winner]:
        raise SystemExit(f"{STEP}: the comparison names {winner} the winner but phase 2 trained "
                         f"{trained}; the figure would show a selection that was not followed")

    species = len(pd.read_csv(need_file(full / "species_counts.csv")))
    return Protocol(
        balanced=sequences(comparison), complete=sequences(config), ratio=class_ratio(config),
        species=species, features=len(FEATURE_COLUMNS), test_share=float(config["test_size"]),
        seed=int(config["seed"]), folds=int(config["cv"]), scoring=str(config["scoring"]),
        cv_f1={MODEL_NAMES[str(row.model)]: float(getattr(row, f"cv_{config['scoring']}"))
               for row in results.itertuples()},
        winner=MODEL_NAMES[winner], pos_weight=float(config["pos_weight"]),
        cutoff=float(final["threshold"].iloc[0]))


def stage_text(protocol: Protocol) -> List[tuple]:
    """``(title, lines)`` per step, in the order of ``STAGES``."""
    scoring = protocol.scoring.upper()
    # One model per line: at the narrowest venue two of them on one line reach the box's edge.
    others = "\n".join(f"{name} {value:.4f}" for name, value in protocol.cv_f1.items()
                       if name != protocol.winner)
    train_share = round((1 - protocol.test_share) * 100)
    return [
        ("Data", [f"balanced set {protocol.balanced:,} (1:1)",
                  f"complete set {protocol.complete:,} (1:{protocol.ratio:.1f})",
                  f"{protocol.features} trinucleotide frequencies",
                  f"{protocol.species:,} species",
                  f"{train_share}/{100 - train_share} split by species, seed {protocol.seed}"]),
        ("Hyper-parameter search", [" · ".join(protocol.cv_f1),
                                    f"grid search, scoring {scoring}",
                                    f"{protocol.folds}-fold CV grouped by species",
                                    "on the training partition only"]),
        ("Decision threshold", [f"the {protocol.folds} folds' out-of-fold scores,",
                                "pooled into one vector",
                                f"a cutoff at every distinct score,\n{scoring} maximised over them",
                                "(Youden's cutoff recorded too)"]),
        ("Comparison and selection", [f"winner by mean CV {scoring},",
                                      "never by the test partition",
                                      f"{protocol.winner} {protocol.cv_f1[protocol.winner]:.4f}",
                                      others]),
        ("Final model (CRAB)", [f"{protocol.winner} refitted on the",
                                "complete set",
                                f"scale_pos_weight {protocol.pos_weight:.1f}",
                                f"its own cutoff {protocol.cutoff:.4f},",
                                "by the same rule"]),
        ("Validation and interpretation", list(VALIDATIONS)),
    ]


def draw(ax, protocol: Protocol, width: float, height: float) -> None:
    """The diagram in millimetres, so that every box is laid out at its printed size.

    The six steps run as a serpentine, left to right and then right to left, so that no arrow has to
    cross the figure back to the margin; each box carries its number, which is what the workflow
    figure cites.
    """
    from matplotlib.patches import Circle, FancyBboxPatch

    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    columns, gap, margin = 3, 7.0, 0.6
    box_w = (width - 2 * margin - gap * (columns - 1)) / columns
    box_h, row_gap = 27.0, 7.0
    line = {"color": "0.3", "linewidth": 0.7}
    rows = [1.0, 1.0 + box_h + row_gap]

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "-|>", "mutation_scale": 6,
                                                        "shrinkA": 0, "shrinkB": 0, **line})

    places = []  # (x, y) per step, in the order of STAGES
    for i in range(len(STAGES)):
        row, column = divmod(i, columns)
        if row % 2:  # the second row reads right to left, so step 4 sits under step 3
            column = columns - 1 - column
        places.append((margin + column * (box_w + gap), rows[row]))

    for i, ((x0, y0), (title, lines)) in enumerate(zip(places, stage_text(protocol))):
        last = i == len(STAGES) - 1
        ax.add_patch(FancyBboxPatch((x0, y0), box_w, box_h, boxstyle="round,pad=0,rounding_size=1.2",
                                    facecolor="0.93" if last else "white", edgecolor="0.3",
                                    linewidth=1.4 if last else 0.7))
        # A long title set at the usual size reaches the number's circle at the narrowest venue.
        ax.text(x0 + box_w / 2 + 3.0, y0 + 3.4, title, ha="center", va="center",
                fontsize=7.5 if len(title) <= 24 else 6.8, weight="bold")
        ax.add_patch(Circle((x0 + 4.2, y0 + 3.4), 2.6, facecolor="0.3", edgecolor="none"))
        ax.text(x0 + 4.2, y0 + 3.4, str(i + 1), ha="center", va="center", fontsize=7.5,
                weight="bold", color="white")
        body = "\n".join(line_text for line_text in lines if line_text)
        ax.text(x0 + box_w / 2, y0 + 7.6, body, ha="center", va="top", fontsize=7, linespacing=1.45)

    for i in range(len(STAGES) - 1):
        (x0, y0), (x1, _) = places[i], places[i + 1]
        if x0 == x1:  # the turn of the serpentine, straight down the column
            arrow(x0 + box_w / 2, y0 + box_h, x0 + box_w / 2, y0 + box_h + row_gap)
        else:
            left_to_right = x1 > x0
            start = x0 + box_w if left_to_right else x0
            arrow(start, y0 + box_h / 2, start + (gap if left_to_right else -gap), y0 + box_h / 2)


def draw_overview(ax, protocol: Protocol, width: float, height: float) -> None:
    """The general view: one row of boxes, each naming a piece of the work, joined by arrows.

    No numbers at all, so nothing here has to agree with the manuscript's own numbering, and no box
    holds a value: the figure says what was done, and the detailed figure says with what.
    """
    from matplotlib.patches import FancyBboxPatch

    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    columns, gap, margin = 3, 9.0, 0.6
    box_w = (width - 2 * margin - gap * (columns - 1)) / columns
    box_h, row_gap = (height - 2.0 - 9.0) / 2, 9.0
    line = {"color": "0.3", "linewidth": 0.7}
    rows = [1.0, 1.0 + box_h + row_gap]
    models = " · ".join(MODEL_NAMES.get(name, name) for name in protocol.cv_f1)

    places = []
    for i in range(len(OVERVIEW)):
        row, column = divmod(i, columns)
        if row % 2:  # the lower row reads right to left, so the arrows never cross the figure
            column = columns - 1 - column
        places.append((margin + column * (box_w + gap), rows[row]))

    for i, ((x0, y0), label) in enumerate(zip(places, OVERVIEW)):
        last = i == len(OVERVIEW) - 1
        ax.add_patch(FancyBboxPatch((x0, y0), box_w, box_h, boxstyle="round,pad=0,rounding_size=1.6",
                                    facecolor="0.93" if last else "white", edgecolor="0.3",
                                    linewidth=1.4 if last else 0.7))
        centred = i != OVERVIEW_MODELS
        ax.text(x0 + box_w / 2, y0 + box_h / 2 if centred else y0 + box_h / 2 - 2.2, label,
                ha="center", va="center", fontsize=8, weight="bold", linespacing=1.3)
        if not centred:
            ax.text(x0 + box_w / 2, y0 + box_h / 2 + 4.6, models, ha="center", va="center",
                    fontsize=6.6, color="0.25")

    for i in range(len(OVERVIEW) - 1):
        (x0, y0), (x1, _) = places[i], places[i + 1]
        if x0 == x1:
            ax.annotate("", (x0 + box_w / 2, y0 + box_h + row_gap), (x0 + box_w / 2, y0 + box_h),
                        arrowprops={"arrowstyle": "-|>", "mutation_scale": 7, "shrinkA": 0,
                                    "shrinkB": 0, **line})
        else:
            left_to_right = x1 > x0
            start = x0 + box_w if left_to_right else x0
            ax.annotate("", (start + (gap if left_to_right else -gap), y0 + box_h / 2),
                        (start, y0 + box_h / 2),
                        arrowprops={"arrowstyle": "-|>", "mutation_scale": 7, "shrinkA": 0,
                                    "shrinkB": 0, **line})


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", help="launch folder holding full/ and balanced_fit/ (default: the newest)")
    parser.add_argument("--out", help="where to write (default: <run>/full/s22_methodology_figure)")
    parser.add_argument("--venue", default="default", choices=sorted(ps.VENUES),
                        help="journal, for the column width")
    args = parser.parse_args(argv)

    require_backend_cwd()
    banner(STEP, "the protocol, step by step")

    import matplotlib
    matplotlib.use("Agg")  # no display on a training machine or over SSH

    if args.run:
        launch = Path(args.run)
    else:
        runs = finished_runs("full")
        if not runs:
            raise SystemExit("no finished full run; name its launch folder with --run")
        launch = runs[0].parent
    protocol = load_protocol(launch)

    out = Path(args.out) if args.out else step_dir(launch / "full", __file__)
    width, height = ps.width_mm("double", args.venue)[0], 63.0
    fig, ax = ps.figure(width="double", height_mm=height, venue=args.venue, constrained=False)
    ax.set_position((0, 0, 1, 1))
    draw(ax, protocol, width, height)
    sources = [launch / phase / name for phase in ("full", "balanced_fit")
               for name in ("run_config.json", "results.csv")]
    sources.append(launch / "full" / "species_counts.csv")
    path = ps.save(fig, out / "fig_methodology.pdf", data=[str(p) for p in sources],
                   rows="every setting of the diagram; see load_protocol", also=["png"])

    # The general view, drawn from the same protocol so the two can never disagree: the paper
    # carries this one, the detailed one supports it.
    height = 46.0
    overview_fig, overview_ax = ps.figure(width="double", height_mm=height, venue=args.venue,
                                          constrained=False)
    overview_ax.set_position((0, 0, 1, 1))
    draw_overview(overview_ax, protocol, width, height)
    overview = ps.save(overview_fig, out / "fig_methodology_overview.pdf",
                       data=[str(p) for p in sources],
                       rows="the names of the algorithms compared; everything else is fixed text",
                       also=["png"])

    for i, (title, lines) in enumerate(stage_text(protocol), start=1):
        print(f"   {i}. {title}: " + "; ".join(text.replace("\n", " ") for text in lines if text))
    print(f"   {path}  (+ .png, + .prov.json)")
    print("   overview, no numbers: " + " -> ".join(label.replace("\n", " ") for label in OVERVIEW))
    print(f"   {overview}  (+ .png, + .prov.json)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
