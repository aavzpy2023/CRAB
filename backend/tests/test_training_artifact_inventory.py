"""Step 15: an inventory that guesses is worse than none.

The point of the file is to tell a reader where an artefact is, that it is the right one, and
whether to expect it in the Zenodo record. So the tests pin the three ways it could lie: calling an
absent file present, hashing a folder in a way that misses a change inside it, and carrying a
declaration whose own fields are wrong.
"""
import json
from pathlib import Path

from app.training.modules.steps import RUNS, published_launch
from app.training.s15_artifact_inventory import (ORDER, Artifact, artifacts_of, declaration_errors,
                                                 digest_folder, main, measure, summary_lines)


def test_an_absent_artifact_is_recorded_as_absent_and_not_skipped():
    """Each machine fills in its own view, so a row must survive the file not being there."""
    row = measure(Artifact("app/training/datasets/nothing_here.fasta", "file", "zenodo", "s03", "s04"))
    assert row["present"] == "no"
    assert row["sha256"] == ""
    assert row["bytes"] == ""  # not zero: zero bytes is a real size a real file can have


def test_a_folder_digest_changes_when_a_file_inside_it_changes(tmp_path):
    (tmp_path / "a.txt").write_text("one")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("two")
    files, total, before = digest_folder(tmp_path)
    assert (files, total) == (2, 6)
    (tmp_path / "sub" / "b.txt").write_text("owt")  # same length, different content
    _, total_after, after = digest_folder(tmp_path)
    assert total_after == total
    assert after != before  # a size-only inventory would have called these the same folder


def test_a_folder_digest_changes_when_a_file_is_renamed(tmp_path):
    (tmp_path / "a.txt").write_text("one")
    _, _, before = digest_folder(tmp_path)
    (tmp_path / "a.txt").rename(tmp_path / "b.txt")
    _, _, after = digest_folder(tmp_path)
    assert after != before  # the digest covers the names, not only the bytes


def test_no_hash_still_counts_the_folder(tmp_path):
    (tmp_path / "a.txt").write_text("one")
    assert digest_folder(tmp_path, with_hash=False) == (1, 3, "")


def test_the_declaration_is_checked_for_faults_no_measurement_would_show():
    errors = declaration_errors((
        Artifact("x", "file", "zenodo", "s01", "s02"),
        Artifact("x", "file", "zenodo", "s01", "s02"),
        Artifact("y", "tree", "zenodo", "s01", "s02"),
        Artifact("z", "file", "someday", "s01", "s02"),
    ))
    assert any("declared twice" in e for e in errors)
    assert any("kind must be" in e for e in errors)
    assert any("disposition must be" in e for e in errors)


def test_a_declared_file_that_is_really_a_folder_is_a_declaration_error(tmp_path):
    (tmp_path / "folder").mkdir()
    errors = declaration_errors((Artifact(str(tmp_path / "folder"), "file", "repo", "s01", "s02"),))
    assert any("found a folder" in e for e in errors)


def test_the_shipped_declaration_is_itself_valid():
    shipped = artifacts_of(RUNS / published_launch())
    assert declaration_errors(shipped) == []
    assert {a.disposition for a in shipped} <= set(ORDER)


def test_an_artifact_missing_with_no_host_is_called_out_and_one_with_a_host_is_not():
    """Absent here is normal for a file that lives on another machine, and a fault otherwise."""
    rows = [measure(Artifact("app/training/datasets/gone.fasta", "file", "zenodo", "s03", "s04")),
            measure(Artifact("app/training/datasets/elsewhere.fasta", "file", "zenodo", "s03", "s04",
                             host="fd-andrey:~/CRAB/backend"))]
    text = "\n".join(summary_lines(rows))
    assert "ABSENT HERE AND NOT DECLARED AS LIVING ELSEWHERE" in text
    assert "gone.fasta" in text.split("ABSENT HERE")[1]
    assert "elsewhere.fasta" not in text.split("ABSENT HERE")[1]


def test_a_rebuilt_artifact_that_is_gone_is_not_reported_as_a_fault():
    """It is deleted to reclaim the disk and remade by its step; flagging it would cry wolf."""
    rows = [measure(Artifact("app/training/runs/gone/fig_shap_dependence.csv", "file", "rebuilt",
                             "s11_shap_figures", "nothing")),
            measure(Artifact("app/training/datasets/gone.fasta", "file", "zenodo", "s03", "s04"))]
    text = "\n".join(summary_lines(rows))
    called_out = text.split("ABSENT HERE")[1]
    assert "gone.fasta" in called_out
    assert "fig_shap_dependence.csv" not in called_out
    assert "  - app/training/runs/gone/fig_shap_dependence.csv" in text  # listed, marked absent


def test_the_published_model_is_the_one_of_the_run_the_paper_quotes():
    """The card names the run; the bytes and the cutoff prove it is that run's model."""
    backend = Path(__file__).resolve().parents[1]
    published = backend / "app" / "models" / "Bacteria.pkl"
    quoted = backend / RUNS / published_launch() / "full" / "models" / "xgboost_booster.pkl"
    assert published.read_bytes() == quoted.read_bytes()
    card = json.loads(published.with_suffix(".json").read_text(encoding="utf-8"))
    assert card["threshold"] == json.loads(quoted.with_suffix(".json").read_text(encoding="utf-8"))["threshold"]


def test_the_inventory_sits_inside_its_run_and_does_not_count_itself(tmp_path, monkeypatch):
    """Written twice over the same data it must say the same thing, or its digest proves nothing."""
    monkeypatch.chdir(tmp_path)
    launch = RUNS / "20260101_0000"
    (launch / "full").mkdir(parents=True)
    (launch / "full" / "results.csv").write_text("f1")
    table = launch / "s15_artifact_inventory" / "artifacts_inventory.csv"
    assert main(["--run", str(launch)]) == 0
    first = table.read_text()
    assert main(["--run", str(launch / "full")]) == 0  # the phase folder is accepted too
    assert table.read_text() == first
    assert f"{launch.as_posix()},folder,repo" in first


def test_what_is_known_of_one_run_is_not_said_of_another():
    large = [a for a in artifacts_of(RUNS / "20990101_0000") if "/full/" in a.path]
    assert large and not any(a.host or "short name" in a.note for a in large)
