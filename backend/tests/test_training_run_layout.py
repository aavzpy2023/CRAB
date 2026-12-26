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
from app.training import s04_tune_hyperparameters as s04
from app.training import s05_fit_threshold_compare as s05
from app.training import s06_train_full as s06
from app.training.modules import paper_style as ps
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


def tail_of_the_chain(backend, monkeypatch):
    """What steps 14.1 to 11 need from outside: the co-author's Rfam files and the ``interpret`` extra.

    The extra is optional on purpose, so its presence is asserted rather than required of the machine
    running the tests.
    """
    for name in s00.RFAM_INPUTS:
        path = backend / "app" / "training" / "datasets" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(s00, "find_spec", lambda name: object())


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
    chain = {module for _, _, module in s00.CHAIN}
    for module in (m for m in s00.READ_FULL if m in chain):
        assert named.pop(module) == str(launch / "full")  # it reads a phase, not the launch
    assert set(named) == {"s04_tune_hyperparameters", "s05_fit_threshold_compare", "s06_train_full", "s17_workflow_figure",
                          "s22_methodology_figure", "s24_supplementary_tables", "s15_artifact_inventory"}
    assert set(named.values()) == {str(launch)}


def test_a_drawing_step_is_asked_for_the_manuscript_width_as_well(backend):
    """The figures the text uses are 165.1 mm, not the journal's 180: both have to come out of the
    run, or the ones the paper was built from were drawn by hand and the run does not hold them."""
    launch = launch_dir("20261223_1930")
    for module in s00.PLOTTING:
        plain = s00.step_argv(module, 2027, 4, launch)
        second = s00.step_argv(module, 2027, 4, launch, None, s00.MANUSCRIPT_VENUE)
        assert "--venue" not in plain, module
        assert second == plain + ["--venue", s00.MANUSCRIPT_VENUE], module
    assert s00.MANUSCRIPT_VENUE in ps.VENUES


def test_the_two_widths_do_not_overwrite_each_other(tmp_path):
    for venue, where in (("default", "fig.pdf"), (s00.MANUSCRIPT_VENUE, f"{s00.MANUSCRIPT_VENUE}/fig.pdf")):
        fig, _ = ps.figure(width="single", venue=venue)
        assert ps.save(fig, tmp_path / "fig.pdf") == tmp_path / where
    assert (tmp_path / "fig.pdf").is_file()
    assert (tmp_path / s00.MANUSCRIPT_VENUE / "fig.pdf").is_file()


@pytest.mark.parametrize("until, expected", [("5", ["2", "3", "4", "5"]), ("6", ["2", "3", "4", "5", "6"]),
                                             (None, ["2", "3", "4", "5", "6", "23", "16", "17", "22", "7", "20",
                                                     "25", "12", "19", "14.1", "14", "21", "10", "11", "24",
                                                     "15"])])
def test_until_follows_the_chain_and_not_the_spelling_of_the_number(backend, capsys, until, expected):
    """As text "16" sorts before "5", which would draw the figure of a run that was never trained."""
    assert s00.main(["--dry-run", *(["--until", until] if until else [])]) == 0
    printed = [line.split(". ")[0].strip() for line in capsys.readouterr().out.splitlines()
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


def test_a_chain_that_needs_an_absent_tool_stops_before_training(backend, monkeypatch, capsys):
    """Step 12 comes hours after the start, which is too late to learn that CPAT is not installed."""
    (backend / "app/training/datasets/ncRNA_top1").mkdir()
    (backend / "app/training/datasets/cRNA_full.fasta").touch()
    monkeypatch.setattr("app.training.modules.coding_tools.missing_tools", lambda **tools: ["Rscript"])
    monkeypatch.setattr("importlib.import_module", lambda name: pytest.fail(f"started {name}"))
    with pytest.raises(SystemExit, match="Nothing started.*step 12"):
        s00.main(["--yes"])
    assert "Rscript" in capsys.readouterr().out
    assert list(RUNS.iterdir()) == []


def test_a_chain_without_the_whole_coding_fasta_stops_before_the_search(backend, monkeypatch):
    """The laptop holds only the balanced sample: steps 2 to 5 would run for hours and step 6 fail."""
    monkeypatch.setattr("importlib.import_module", lambda name: pytest.fail(f"started {name}"))
    with pytest.raises(SystemExit, match="Nothing started.*step 6"):
        s00.main(["--yes", "--until", "6"])
    assert s00.unmet_needs(["s04_tune_hyperparameters", "s05_fit_threshold_compare"], {}) == []


def test_the_chain_checks_exactly_the_rfam_files_the_steps_read(backend):
    """A list of its own would drift from the steps and let the chain start without a file."""
    from app.training import s14_1_rfam_benchmark as bench
    from app.training import s14_validate_rfam as rfam

    read = {bench.REGIONS, bench.FASTA, bench.EXCLUDED, bench.RETAINED,
            rfam.REGIONS, rfam.FASTA, rfam.RETAINED, rfam.FAMILIES_IN_TRAINING}
    datasets = bench.RFAM_DIR.parent  # app/training/datasets, which DATA names relative to backend/
    assert set(s00.RFAM_INPUTS) == {str(path.relative_to(datasets)) for path in read}


def test_a_chain_without_the_rfam_set_stops_before_training(backend, monkeypatch, capsys):
    """The set is 70 MB and git-ignored, so a fresh clone reaches step 14.1 with nothing to score."""
    (backend / "app/training/datasets/ncRNA_top1").mkdir()
    (backend / "app/training/datasets/cRNA_full.fasta").touch()
    monkeypatch.setattr("app.training.modules.coding_tools.missing_tools", lambda **tools: [])
    monkeypatch.setattr(s00, "find_spec", lambda name: object())
    monkeypatch.setattr("importlib.import_module", lambda name: pytest.fail(f"started {name}"))
    with pytest.raises(SystemExit, match="Nothing started.*steps 14.1 and 14"):
        s00.main(["--yes"])
    assert "datasets/rfam" in capsys.readouterr().out


def test_a_chain_without_the_interpret_extra_stops_before_training(backend, monkeypatch, capsys):
    """``shap`` and ``matplotlib`` are an optional extra: absent, steps 10 and 11 fail at the end."""
    (backend / "app/training/datasets/ncRNA_top1").mkdir()
    (backend / "app/training/datasets/cRNA_full.fasta").touch()
    tail_of_the_chain(backend, monkeypatch)
    monkeypatch.setattr("app.training.modules.coding_tools.missing_tools", lambda **tools: [])
    monkeypatch.setattr(s00, "find_spec", lambda name: None if name == "shap" else object())
    monkeypatch.setattr("importlib.import_module", lambda name: pytest.fail(f"started {name}"))
    with pytest.raises(SystemExit, match="Nothing started.*steps 10 and 11"):
        s00.main(["--yes"])
    assert "interpret" in capsys.readouterr().out


def test_the_tools_do_not_hold_back_a_chain_that_ends_before_them(backend, monkeypatch):
    (backend / "app/training/datasets/ncRNA_top1").mkdir()
    (backend / "app/training/datasets/cRNA_full.fasta").touch()
    monkeypatch.setattr("app.training.modules.coding_tools.missing_tools", lambda **tools: ["Rscript"])
    monkeypatch.setattr("importlib.import_module", lambda name: _ok())
    assert s00.main(["--yes", "--until", "7"]) == 0


def test_step_12_is_given_the_tools_that_were_checked(backend, monkeypatch):
    """Checking one CPC2 and running another would let the chain fail hours after it said yes."""
    (backend / "app/training/datasets/ncRNA_top1").mkdir()
    (backend / "app/training/datasets/cRNA_full.fasta").touch()
    tail_of_the_chain(backend, monkeypatch)
    checked, given = {}, {}
    monkeypatch.setattr("app.training.modules.coding_tools.missing_tools",
                        lambda **tools: checked.update(tools) or [])

    def step(name):
        class _Step:
            @staticmethod
            def main(argv):
                given[name.rpartition(".")[2]] = argv
                return 0
        return _Step

    monkeypatch.setattr("importlib.import_module", step)
    assert s00.main(["--yes", "--cpat-home", "mine/bin", "--cpc2-home", "/opt/cpc2"]) == 0
    assert checked == {"cpat_home": backend / "mine/bin", "cpc2_home": Path("/opt/cpc2"),
                       "cpc2_python": str(backend / "mine/bin/python")}
    argv = given["s12_compare_tools_cpc2_cpat"]
    assert argv[2:] == ["--cpat-home", str(backend / "mine/bin"), "--cpc2-home", "/opt/cpc2",
                        "--cpc2-python", str(backend / "mine/bin/python")]
    assert not any("cpc2" in str(arg) for name, args in given.items() if name[:3] != "s12" for arg in args)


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


def test_the_paper_group_holds_the_steps_that_are_not_in_the_chain(backend):
    """The two groups must not overlap: a step in both would be run twice by anyone who runs the
    chain and then ``--paper``, and step 27 refits a model."""
    chain = {module for _, _, module in s00.CHAIN}
    paper = {module for _, _, module in s00.PAPER}

    assert chain & paper == set()
    assert paper == {"s26_baselines", "s27_logistic_baseline", "s28_algorithm_test",
                     "s29_species_dispersion", "s30_length_performance"}


def test_step_29_is_given_the_label_columns_when_the_complete_table_is_not_here(backend, monkeypatch,
                                                                               tmp_path):
    """The complete table is 5 GB and lives on the training machine; the two columns step 29 reads
    are 700 KB. A machine that holds only those must still be able to run the group."""
    monkeypatch.setattr(s00, "DATA", tmp_path)
    launch = launch_dir("20261223_1930")
    labels = tmp_path / "table_full_labels.csv.gz"

    assert s00.step_argv("s29_species_dispersion", 2027, 4, launch) == ["--run", str(launch / "full")]

    labels.touch()
    assert s00.step_argv("s29_species_dispersion", 2027, 4, launch) == [
        "--run", str(launch / "full"), "--table", str(labels)]

    (tmp_path / "table_full.csv").touch()  # with the real table there, it is the one the run recorded
    assert s00.step_argv("s29_species_dispersion", 2027, 4, launch) == ["--run", str(launch / "full")]


def test_step_30_asks_for_the_fasta_only_when_it_has_no_cached_lengths(backend, monkeypatch, tmp_path):
    """Reading 4.3 GB of FASTA once is the price of the length table; reading it twice is waste, and
    a machine that has the cache does not need the FASTA at all."""
    monkeypatch.setattr(s00, "DATA", tmp_path)

    needs = s00.unmet_needs(["s30_length_performance"], {})
    assert len(needs) == 2 and all("step 30:" in need for need in needs)

    (tmp_path / "table_full_lengths.csv.gz").touch()
    assert s00.unmet_needs(["s30_length_performance"], {}) == []


def test_step_29_says_in_advance_what_it_has_no_way_of_reading(backend, monkeypatch, tmp_path):
    """Both of its inputs come from outside the chain, so a plan that includes it on a bare machine
    has to say so before the group starts."""
    monkeypatch.setattr(s00, "DATA", tmp_path)

    needs = s00.unmet_needs(["s29_species_dispersion"], {})

    assert any("step 29: the training table" in need for need in needs)
    assert any("lineages of the external species" in need for need in needs)


def test_the_paper_steps_are_told_which_phase_to_read(backend):
    """Steps 27 and 28 read the balanced phase, not the launch: given the launch they would look
    for a ``run_config.json`` that is not there and refuse."""
    launch = launch_dir("20261223_1930")
    argv = {module: s00.step_argv(module, 2027, 4, launch) for _, _, module in s00.PAPER}

    # Step 26 keeps its tables beside the full-data phase, which is where the run of record has
    # them; given the launch it would write a second, divergent copy one level up.
    assert argv["s26_baselines"] == ["--run", str(launch / "full")]
    for module in s00.BALANCED_PHASE:
        assert argv[module] == ["--run", str(launch / "balanced_fit")], module


def test_the_human_collection_is_declared_as_a_need_of_step_26(backend, monkeypatch, tmp_path):
    """It is the reason step 26 is outside the chain, so a run that plans it on a machine without
    those two files has to be told before it starts, not when it gets there."""
    monkeypatch.setattr(s00, "DATA", tmp_path)
    needs = s00.unmet_needs(["s26_baselines"], {})

    assert len(needs) == 2
    assert all("step 26: the human collection" in need for need in needs)
    assert {"Homo_sapiens.GRCh38.ncrna.fa", "Homo_sapiens.GRCh38.cds.all.fa"} == {
        Path(need.split(" in ")[1]).name for need in needs}
