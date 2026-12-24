"""One launch leaves one dated folder, with every phase and step of it inside.

Until 2026-12-23 each training phase stamped a folder of its own, so a single chain left
``balanced_tune_<t1>``, ``balanced_fit_<t2>`` and ``full_<t3>`` side by side in ``runs/`` and nothing
recorded that the three belonged together (user decision to nest them). The phases are not run here:
``run_cli`` is replaced, because what is under test is where each phase is told to write, not what it
computes.
"""
import ast
import importlib  # noqa: F401  (patched by name in one test)
import json
from pathlib import Path

import pytest

from app.training import s00_run_all as s00
from app.training import s04_tune as s04
from app.training import s05_fit_compare as s05
from app.training import s06_train_full as s06
from app.training.modules.steps import RUNS, finished_runs, launch_dir, step_dir


@pytest.fixture
def backend(tmp_path, monkeypatch):
    """A working directory shaped like ``backend/``, since every path in the steps is relative."""
    (tmp_path / "app" / "training" / "runs").mkdir(parents=True)
    (tmp_path / "app" / "training" / "datasets").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def finished(folder, mtime=None):
    """A phase folder that reached its end, which is what ``run_config.json`` records."""
    folder.mkdir(parents=True, exist_ok=True)
    config = folder / "run_config.json"
    config.write_text(json.dumps({"models": ["xgboost"]}))
    if mtime is not None:
        import os
        os.utime(config, (mtime, mtime))
    return folder


def capture(monkeypatch, module):
    """Replace the real training call and keep the argument list it was given."""
    calls = {}

    def fake_run_cli(argv, log=None, title=None):
        calls["argv"] = [str(a) for a in argv]
        calls["log"] = str(log)
        return 0

    monkeypatch.setattr(module, "run_cli", fake_run_cli)
    return calls


def out_of(calls):
    return calls["argv"][calls["argv"].index("--out") + 1]


def test_a_launch_holds_its_phases_and_their_steps(backend):
    launch = launch_dir("20261223_1930")
    assert launch == RUNS / "20261223_1930"
    script = "/anywhere/s07_validate_external.py"
    assert step_dir(launch / "full", script) == launch / "full" / "s07_validate_external"


@pytest.mark.parametrize("script", sorted(Path(s00.__file__).parent.glob("s[0-9]*.py")),
                         ids=lambda path: path.stem)
def test_every_step_names_its_folder_after_its_own_file(script):
    calls = [node for node in ast.walk(ast.parse(script.read_text(encoding="utf-8")))
             if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "step_dir"]
    assert all(ast.unparse(call.args[1]) == "__file__" for call in calls)


def test_the_chain_tells_every_phase_the_same_launch(backend):
    launch = launch_dir("20261223_1930")
    runs = {module: s00.step_argv(module, 2027, 4, launch)
            for _, _, module in s00.CHAIN}
    named = {module: argv[argv.index("--run") + 1] for module, argv in runs.items() if "--run" in argv}
    assert named.pop("s16_taxonomy_figure") == str(launch / "full")  # it reads a phase, not the launch
    assert set(named) == {"s04_tune", "s05_fit_compare", "s06_train_full", "s17_workflow_figure",
                          "s15_artifact_inventory"}
    assert set(named.values()) == {str(launch)}


@pytest.mark.parametrize("until, expected", [("5", ["2", "3", "4", "5"]), ("6", ["2", "3", "4", "5", "6"]),
                                             (None, ["2", "3", "4", "5", "6", "16", "17", "15"])])
def test_until_follows_the_chain_and_not_the_spelling_of_the_number(backend, capsys, until, expected):
    """As text "16" sorts before "5", which would draw the figure of a run that was never trained."""
    assert s00.main(["--dry-run", *(["--until", until] if until else [])]) == 0
    printed = [line.split(".")[0].strip() for line in capsys.readouterr().out.splitlines()
               if "(python -m app.training." in line]
    assert printed == expected


def test_a_dry_run_stamps_nothing(backend, capsys):
    assert s00.main(["--dry-run", "--yes"]) == 0
    assert list(RUNS.iterdir()) == []
    assert "goes under" in capsys.readouterr().out


def test_the_chain_accepts_the_launch_folder_it_is_given(backend, capsys, monkeypatch):
    """A script that scores the model afterwards must be able to name the folder in advance, rather
    than hunting for the newest run and risking an older one when a phase fails."""
    # The chain imports each step inside main(), so the patch goes on importlib itself.
    monkeypatch.setattr("importlib.import_module", lambda name: _ok())

    assert s00.main(["--run", "app/training/runs/mine", "--until", "2", "--yes"]) == 0
    assert "app/training/runs/mine/" in capsys.readouterr().out
    assert (RUNS / "mine").is_dir()


def _ok():
    class _Step:
        @staticmethod
        def main(argv):
            return 0
    return _Step


def test_each_phase_writes_inside_the_launch_it_was_given(backend, monkeypatch):
    launch = launch_dir("20261223_1930")
    (backend / "app" / "training" / "datasets" / "ncRNA.fasta").write_text(">a\nACGT\n")
    (backend / "app" / "training" / "datasets" / "cRNA_full.fasta").write_text(">b\nACGT\n")

    search = capture(monkeypatch, s04)
    assert s04.main(["--run", str(launch), "--n-jobs", "1"]) == 0
    assert out_of(search) == str(launch / "balanced_tune")

    finished(launch / "balanced_tune")
    fit = capture(monkeypatch, s05)
    assert s05.main(["--from", str(launch / "balanced_tune"), "--n-jobs", "1"]) == 0
    assert out_of(fit) == str(launch / "balanced_fit")

    full = capture(monkeypatch, s06)
    assert s06.main(["--run", str(launch), "--model", "xgboost", "--n-jobs", "1",
                     "--coding", str(backend / "app/training/datasets/cRNA_full.fasta")]) == 0
    assert out_of(full) == str(launch / "full")


def test_the_fit_joins_the_launch_of_the_search_it_reads(backend, monkeypatch):
    """Running step 5 on its own must not open a second folder for the same launch."""
    launch = launch_dir("20261223_1930")
    finished(launch / "balanced_tune")
    fit = capture(monkeypatch, s05)
    assert s05.main([]) == 0
    assert out_of(fit) == str(launch / "balanced_fit")


def test_phase_two_joins_the_launch_of_the_phase_one_it_took_the_winner_from(backend, monkeypatch):
    launch = launch_dir("20261223_1930")
    run = finished(launch / "balanced_fit")
    (run / "results.csv").write_text("model,cv_f1\nxgboost,0.99\n")
    (backend / "app" / "training" / "datasets" / "ncRNA.fasta").write_text(">a\nACGT\n")
    (backend / "app" / "training" / "datasets" / "cRNA_full.fasta").write_text(">b\nACGT\n")

    full = capture(monkeypatch, s06)
    assert s06.main(["--from", str(run), "--n-jobs", "1",
                     "--coding", str(backend / "app/training/datasets/cRNA_full.fasta")]) == 0
    assert out_of(full) == str(launch / "full")


def test_finished_runs_sees_both_layouts_and_orders_them_by_when_they_ended(backend):
    """A run made before the change, on any machine, must stay discoverable."""
    old = finished(RUNS / "balanced_fit_20261222_1843", mtime=1_000)
    new = finished(RUNS / "20261223_1930" / "balanced_fit", mtime=2_000)
    finished(RUNS / "20261223_1930" / "balanced_tune", mtime=1_500)
    (RUNS / "20261223_2100" / "balanced_fit").mkdir(parents=True)  # interrupted: no run_config.json

    assert finished_runs("balanced_fit*") == [new, old]


def test_shap_explains_the_full_model_unless_told_otherwise(backend):
    """The paper's SHAP figures are the full model's, whichever phase finished last."""
    from app.training.s10_shap import newest_run

    launch = RUNS / "20261223_1930"
    for phase, mtime in (("full", 1_000), ("balanced_fit", 2_000)):
        run = finished(launch / phase, mtime=mtime)
        (run / "models").mkdir()
        (run / "results.csv").touch()
    assert newest_run() == launch / "full"
