#!/usr/bin/env python3
"""Matplotlib house style for journal figures, and the provenance record that goes with them.

Vendored into the project on purpose: the figures of the paper must be reproducible from a
clone and from the standalone bundle, so this file cannot live outside the repository.

Usage, from a figure script:

    import paper_style as ps

    fig, ax = ps.figure(width="single", height=0.72, venue="elsevier")
    ax.plot(...)
    ps.save(fig, "fig03_calibration.pdf",
            data=["../results/02_oof.csv"], rows="all folds, model=rf", seed=0)

The figure is drawn at its final physical size, so nothing is scaled afterwards
and no font size is divided by a scale factor. `save` writes the figure and a
`<stem>.prov.json` sidecar recording the script, every input file with its
SHA-256, the row selection, the seed, the git commit and the sizes, which is
what `lint_figure.py` and the audit skills check against.

Requires matplotlib. Everything else is standard library.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

MM = 1 / 25.4  # millimetres to inches

# Column widths in millimetres. A journal's own author guidelines override these.
VENUES: dict[str, dict[str, float]] = {
    "default": {"single": 85.0, "onehalf": 120.0, "double": 180.0},
    "elsevier": {"single": 90.0, "onehalf": 140.0, "double": 190.0},
    "springer": {"single": 84.0, "onehalf": 129.0, "double": 174.0},
    "wiley": {"single": 80.0, "onehalf": 120.0, "double": 166.0},
    "acs": {"single": 82.6, "onehalf": 120.0, "double": 177.8},
    "ieee": {"single": 88.9, "onehalf": 130.0, "double": 181.0},
    "nature": {"single": 89.0, "onehalf": 120.0, "double": 183.0},
    "plos": {"single": 83.0, "onehalf": 120.0, "double": 173.0},
    # Not a journal: the text width of a Letter page with one-inch margins, which is what Word
    # and Google Docs give by default. A manuscript circulated as a document, not as LaTeX, has
    # its figures placed at that width, and a figure drawn narrower and then stretched (or wider
    # and then shrunk) carries its font sizes with it. Added here, not in the skill's own file.
    "gdocs": {"single": 80.0, "onehalf": 120.0, "double": 165.1},
}

# Okabe-Ito: eight hues that stay distinguishable under the common colour-vision
# deficiencies. Black is last so a two-series figure is orange and blue, not
# orange and black.
OKABE_ITO = ["#E69F00", "#56B4E9", "#009E73", "#F0E442",
             "#0072B2", "#D55E00", "#CC79A7", "#000000"]

# Marker and dash cycles, to encode a series twice (see references/design.md §6).
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
DASHES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (5, 1)), (0, (1, 1)), (0, (4, 2, 1, 2))]

_BASE_RC: dict[str, object] = {
    # Fonts: 7 pt floor, so nothing is below the legibility minimum at final size.
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.titlesize": 9,
    # Embedded TrueType, never type 3: some journals reject type-3 outright.
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    # Ink: thin lines, no box, a light grid only where values are read off.
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.35,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.5,
    "lines.markeredgewidth": 0.6,
    "patch.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "legend.borderaxespad": 0.3,
    # Errorbars: a visible cap, so a bar is not mistaken for a line.
    "errorbar.capsize": 2.0,
    # Output: never bbox="tight". constrained_layout already fits the content, and
    # trimming on save changes the physical width, which is the one thing that must
    # stay exactly at the journal's column.
    "savefig.bbox": None,
    "savefig.dpi": 600,
    "savefig.facecolor": "white",
    "figure.facecolor": "white",
    "figure.dpi": 150,
    "axes.prop_cycle": mpl.cycler(color=OKABE_ITO),
}


def rc(extra: dict | None = None) -> dict:
    """The house rcParams, optionally overridden. Apply with `plt.rcParams.update(ps.rc())`."""
    out = dict(_BASE_RC)
    if extra:
        out.update(extra)
    return out


def width_mm(width: str | float, venue: str = "default") -> tuple[float, str]:
    """Resolve a width to millimetres. Returns (mm, note) where note is '' when exact."""
    if isinstance(width, (int, float)):
        return float(width), ""
    table = VENUES.get(venue.lower())
    note = ""
    if table is None:
        table = VENUES["default"]
        note = f"venue {venue!r} unknown, using the generic {table[width]:.0f} mm"
    if width not in table:
        raise ValueError(f"width must be one of {sorted(table)} or a number in mm, got {width!r}")
    return table[width], note


def figure(width: str | float = "single", height: float | None = 0.72, *,
           venue: str = "default", height_mm: float | None = None,
           nrows: int = 1, ncols: int = 1, rc_extra: dict | None = None,
           constrained: bool = True, **subplots_kw):
    """Open a figure at its final physical size.

    width: 'single', 'onehalf', 'double', or millimetres.
    height: fraction of the width (0.72 is a readable default for one panel).
    height_mm: absolute height in millimetres, overriding `height`.
    constrained: False when a third-party plotting function will call `plt.tight_layout`
        itself, which matplotlib refuses to mix with constrained layout once that function
        has added a colour bar. The physical size is unaffected: tight layout moves the
        axes inside the figure, it does not resize it.
    Remaining keyword arguments go to `plt.subplots` (sharex, gridspec_kw, ...).
    """
    w_mm, note = width_mm(width, venue)
    h_mm = height_mm if height_mm is not None else w_mm * (height if height is not None else 0.72)
    if h_mm > 230:
        note = (note + "; " if note else "") + f"height {h_mm:.0f} mm needs a page of its own"
    plt.rcParams.update(rc(rc_extra))
    fig, axes = plt.subplots(nrows, ncols, figsize=(w_mm * MM, h_mm * MM),
                             constrained_layout=constrained, **subplots_kw)
    fig._paper_style = {"width_mm": round(w_mm, 2), "height_mm": round(h_mm, 2),
                        "venue": venue, "note": note}
    if note:
        print(f"paper_style: {note}", file=sys.stderr)
    return fig, axes


def panel_labels(axes, labels: str = "abcdefgh", *, weight: str = "bold",
                 x: float = -0.02, y: float = 1.04) -> None:
    """Letter the panels in reading order. Define every letter used in the caption."""
    flat = [axes] if not hasattr(axes, "__iter__") else list(getattr(axes, "flat", axes))
    for ax, letter in zip(flat, labels):
        ax.text(x, y, f"({letter})", transform=ax.transAxes, ha="right", va="bottom",
                fontweight=weight, fontsize=plt.rcParams["axes.labelsize"])


def style_series(n: int) -> list[dict]:
    """n series, each encoded twice: colour plus marker, colour plus dash."""
    return [{"color": OKABE_ITO[i % len(OKABE_ITO)],
             "marker": MARKERS[i % len(MARKERS)],
             "linestyle": DASHES[i % len(DASHES)]} for i in range(n)]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit(start: Path) -> str | None:
    """HEAD, with ``-dirty`` when the tree is not clean.

    A figure is usually drawn before the code that draws it is committed, so a bare HEAD names the
    commit BEFORE the script that produced the figure: checking it out gives a different figure. The
    suffix says the record cannot be trusted to a commit; ``script_sha256`` is what pins the code.

    Untracked files are not dirt: every run writes its own folder under ``runs/``, so counting them
    would stamp ``-dirty`` on every figure the chain ever draws and the suffix would say nothing.
    """
    try:
        out = subprocess.run(["git", "-C", str(start), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        head = out.stdout.strip()
        if not head:
            return None
        status = subprocess.run(["git", "-C", str(start), "status", "--porcelain",
                                 "--untracked-files=no"],
                                capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return f"{head}-dirty" if status.stdout.strip() else head


def _drawing_script() -> Path | None:
    """The file of the nearest caller outside this module: the step that drew the figure.

    Not ``sys.argv[0]``, which under ``s00_run_all`` is the chain runner: every figure of a chained
    run then recorded the same script and the same digest, and the record named none of the code
    that drew it.
    """
    frame = inspect.currentframe()
    here = Path(__file__).resolve()
    while frame is not None:
        candidate = Path(frame.f_code.co_filename)
        if candidate.resolve() != here:
            return candidate.resolve() if candidate.exists() else None
        frame = frame.f_back
    return None


#: Nothing was passed, as against a commit that was looked up and is genuinely unknown.
_UNSET = object()


def provenance(path: Path, data: list[str | Path], rows: str | None, seed: int | None,
               extra: dict | None, size: dict | None, *, commit: object = _UNSET) -> dict:
    """The record written beside a figure. Missing input files are recorded as missing.

    commit: read before the figure was written. Rewriting a figure the repository already tracks
    makes the tree dirty against the figure itself, so looking the commit up here would describe
    the output rather than the code that drew it.
    """
    script = _drawing_script()
    inputs = []
    for item in data:
        p = Path(item)
        entry: dict[str, object] = {"path": str(p), "resolved": str(p.resolve()) if p.exists() else None}
        if p.is_file():
            entry["sha256"] = _sha256(p)
            entry["bytes"] = p.stat().st_size
        else:
            entry["missing"] = True
        inputs.append(entry)
    return {
        "figure": path.name,
        "format": path.suffix.lstrip(".").lower(),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": str(script) if script else None,
        # The commit can only name the code when the figure was drawn from a committed tree, which is
        # rarely the case; the digest of the script itself always can.
        "script_sha256": _sha256(script) if script and script.is_file() else None,
        "git_commit": (_git_commit(script.parent if script else Path.cwd())
                       if commit is _UNSET else commit),
        "inputs": inputs,
        "rows": rows,
        "seed": seed,
        "size": size,
        "software": {"python": platform.python_version(), "matplotlib": mpl.__version__},
        **({"extra": extra} if extra else {}),
    }


def save(fig, path: str | Path, *, data: list[str | Path] | None = None,
         rows: str | None = None, seed: int | None = None, extra: dict | None = None,
         also: list[str] | None = None, **savefig_kw) -> Path:
    """Save the figure and write its provenance sidecar.

    data: every file the figure was drawn from, so the record can be verified.
    rows: how the rows and columns were selected, in words.
    also: extra formats to emit beside the main one, e.g. ['png'] for a preprint.

    The creation timestamp is left out of the file. Both backends stamp it by default, which was the
    only thing that differed when a figure was redrawn from the same table by the same code: without
    it, redrawing a figure reproduces it byte for byte and a digest is enough to check one.

    A figure drawn for a venue other than the journal goes in a subfolder named for it, so one step
    can emit both widths without the second overwriting the first. The caller may name that folder
    itself; it is not nested twice.
    """
    path = Path(path)
    # Before any file is written: a figure the repository already tracks would otherwise appear in
    # git status the moment it is rewritten, and stamp its own record '-dirty'.
    drawn_by = _drawing_script()
    commit = _git_commit(drawn_by.parent if drawn_by else Path.cwd())
    size = getattr(fig, "_paper_style", None)
    venue = (size or {}).get("venue")
    if venue and venue != "default" and path.parent.name != venue:
        path = path.parent / venue / path.name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        raise ValueError("JPEG is for photographs, not plots: save PDF, or PNG if a raster is required")
    metadata = dict(savefig_kw.get("metadata") or {})  # copied: the caller's dict is not ours to edit
    for ext in (path.suffix.lstrip("."), *(e.lstrip(".") for e in also or [])):
        # The two backends spell the same field differently, and each ignores the other's key.
        metadata.setdefault("CreationDate" if ext.lower() == "pdf" else "Creation Time", None)
    savefig_kw["metadata"] = metadata
    fig.savefig(path, **savefig_kw)
    for ext in also or []:
        fig.savefig(path.with_suffix("." + ext.lstrip(".")), **savefig_kw)
    if size is None:
        w, h = fig.get_size_inches()
        size = {"width_mm": round(float(w) / MM, 2), "height_mm": round(float(h) / MM, 2),
                "venue": None, "note": "figure was not opened with paper_style.figure"}
    record = provenance(path, list(data or []), rows, seed, extra, size, commit=commit)
    path.with_suffix(".prov.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return path
