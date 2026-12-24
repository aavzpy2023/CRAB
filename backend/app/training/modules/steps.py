"""Shared support for the numbered step scripts (``s01_...`` to ``s07_...``).

The steps are what a reader follows; this module is only the plumbing they share, so it carries no
step number of its own. Everything here is pure Python with no shell, no ``tmux`` and no POSIX-only
call, because the same files are meant to run on Windows and to be shipped inside ``standalone.zip``
for a reviewer to follow (user decision, 2026-12-22).

A step never reimplements the training logic: it builds the argument list for
``app.training.modules.cli`` and calls it in this same process, so there is one implementation of every
computation and the exact command is printed before it runs.
"""
import importlib
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence

DATA = Path("app/training/datasets")
RUNS = Path("app/training/runs")  # outside datasets/ so git tracks the results
MODELS = Path("app/models")  # what the API serves
REQUIRED_PACKAGES = ("numpy", "pandas", "sklearn", "joblib", "xgboost", "Bio", "pydantic")
INSTALL_HINT = "pip install numpy pandas scikit-learn joblib xgboost biopython pydantic"


def require_backend_cwd() -> None:
    """Every path here is relative to ``backend/``, and ``-m`` needs it on ``sys.path``."""
    if not Path("app/training").is_dir():
        raise SystemExit("Run this from backend/:  python -m app.training.<step>")


def check_packages() -> None:
    missing = [name for name in REQUIRED_PACKAGES if not importlib.util.find_spec(name)]
    if missing:
        raise SystemExit(f"Missing packages: {', '.join(missing)}\nInstall them with: {INSTALL_HINT}")


def default_jobs() -> int:
    """Leave two threads for the machine, and never return less than one."""
    return max(1, (os.cpu_count() or 4) - 2)


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M")


def banner(step: str, title: str) -> None:
    print(f"\n=== {step}  {title}")
    print(f"    python {sys.version.split()[0]} | {os.cpu_count() or '?'} threads available")


def ask(question: str, default: str) -> str:
    """Ask once; an empty answer, or no terminal at all, keeps the default."""
    try:
        answer = input(f"{question} [{default}]: ").strip()
    except EOFError:
        return default
    return answer or default


def ask_choice(question: str, default: str, options: Sequence[str]) -> str:
    while True:
        answer = ask(f"{question} ({'/'.join(options)})", default)
        if answer in options:
            return answer
        print(f"  choose one of: {', '.join(options)}")


def confirm(question: str, default: str = "yes") -> bool:
    return ask_choice(question, default, ("yes", "no")) == "yes"


def need_file(path: Path, hint: str = "") -> Path:
    if not Path(path).is_file():
        raise SystemExit(f"Missing file: {path}{(' — ' + hint) if hint else ''}")
    return Path(path)


def warn_if_huge(path: Path, limit_mb: int = 1000) -> None:
    """``build-table`` holds one Python row per sequence, so a multi-GB FASTA can exhaust RAM."""
    size_mb = Path(path).stat().st_size // 1048576
    if size_mb > limit_mb:
        print(f"WARNING: {path} is {size_mb} MB. The table is built in memory, one row per sequence.")
        print("         Run s03_1_estimate_runtime first and check the free memory.")


def launch_dir(name: Optional[str] = None) -> Path:
    """The folder of one launch: ``runs/<date>_<time>/``, created if needed.

    Everything one launch produces hangs from it: a subfolder per training phase
    (``balanced_tune/``, ``balanced_fit/``, ``full/``) and, under each of those, the steps that read
    its model. Until 2026-12-23 every phase stamped a folder of its own, so one launch left three
    siblings bearing three different times and nothing said which belonged together (user decision).
    """
    folder = RUNS / (name or stamp())
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def finished_runs(pattern: str) -> List[Path]:
    """Phase folders matching ``pattern`` that reached the end, newest first.

    ``run_config.json`` is written only once every model has finished, so its absence marks a run
    that was interrupted; taking one of those as a starting point would silently use partial results.
    Both layouts are searched — ``runs/<launch>/<phase>/`` and the pre-2026-12-23
    ``runs/<phase>_<stamp>/`` — because runs made under the old one are still on some machines.
    Ordering is by when ``run_config.json`` was written, since a nested phase folder carries no time
    in its own name and comparing it with a stamped one by name would put every old run first.
    """
    found = [p for p in (*RUNS.glob(pattern), *RUNS.glob(f"*/{pattern}"))
             if (p / "run_config.json").is_file()]
    return sorted(found, key=lambda p: (p / "run_config.json").stat().st_mtime, reverse=True)


def step_dir(run: Path, script: str) -> Path:
    """Where one step of one run writes: ``<run>/<script name>/``, created if needed.

    A step passes its own ``__file__``, so the folder is named after the script that wrote it
    (``full/s07_validate_external/``) and says what it holds without opening the code; nobody
    types the name, so it cannot drift from the script's (user decision, 2026-12-24).

    A run folder is named for when it started and holds nothing but that run, one subfolder per
    step. The numbers a section quotes therefore sit together under one timestamp, instead of being
    spread over sibling folders whose contents nothing ties to the same run (user decision,
    2026-12-23). The run's own identity — ``run_config.json``, ``results.csv``, ``models/`` — stays
    at its root, so ``finished_runs`` is unaffected and a step folder is never mistaken for a run.
    """
    folder = run / Path(script).stem
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def published_launch(models: Path = MODELS) -> str:
    """The launch the served model came from, the run of record; empty when no card says.

    ``Bacteria.json`` is the only place that name is kept, and step 18 the only one that writes it.
    """
    card = models / "Bacteria.json"
    return json.loads(card.read_text(encoding="utf-8")).get("run", "") if card.is_file() else ""


def publication_notice(launch: Path) -> str:
    """What to say at the end of a training whose model is not the one being served."""
    current = published_launch()
    if launch.name == current or not (launch / "full" / "run_config.json").is_file():
        return ""
    return (f"\n   NOT PUBLISHED: the web and the paper still use {current or 'no run'}, not {launch.name}.\n"
            f"   To adopt this one: python -m app.training.s18_publish_run --run {launch}")


class _Tee:
    """Write to the terminal and to the log at once, so a long run is watchable and recorded."""

    def __init__(self, stream, handle):
        self._stream, self._handle = stream, handle

    def write(self, text):
        self._stream.write(text)
        self._handle.write(text)
        self._handle.flush()
        return len(text)

    def flush(self):
        self._stream.flush()
        self._handle.flush()

    def isatty(self):
        return self._stream.isatty()


def run_cli(argv: List[str], log: Optional[Path] = None, title: str = "") -> int:
    """Print the command, then run ``app.training.modules.cli`` with it in this process.

    In-process on purpose: a subprocess would need the interpreter's path resolved differently on
    each platform, and the exception of a failed run would be lost behind an exit code.
    """
    from app.training.modules.cli import main as cli_main

    printable = "python -m app.training.modules.cli " + " ".join(str(a) for a in argv)
    if title:
        print(f"\n-- {title}")
    print(f"   {printable}")
    if log is None:
        return cli_main([str(a) for a in argv])

    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as handle:
        handle.write(f"\n$ {printable}\n")
        saved_out, saved_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Tee(saved_out, handle), _Tee(saved_err, handle)
        try:
            return cli_main([str(a) for a in argv])
        finally:
            sys.stdout, sys.stderr = saved_out, saved_err


def tmux_available() -> bool:
    """``--detach`` is a convenience where tmux exists; Windows runs in the foreground instead."""
    return shutil.which("tmux") is not None
