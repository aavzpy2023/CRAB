"""The provenance record the figure steps share: which code it names, and what ``-dirty`` means.

Both facts were wrong in the run of 2026-12-24: every chained figure recorded ``s00_run_all`` as its
script, and the suffix fired on the run folder the chain had just written, so it never cleared.
"""
import subprocess
from pathlib import Path

import pytest

from app.training.modules import paper_style as ps


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)


@pytest.fixture
def repo(tmp_path):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "t@t")
    git(tmp_path, "config", "user.name", "t")
    (tmp_path / "step.py").write_text("x = 1\n")
    git(tmp_path, "add", "step.py")
    git(tmp_path, "commit", "-qm", "first")
    return tmp_path


def test_the_run_folder_the_chain_writes_does_not_make_the_tree_dirty(repo):
    assert len(ps._git_commit(repo)) == 40
    (repo / "runs").mkdir()
    (repo / "runs" / "fig.pdf").write_bytes(b"%PDF-")
    assert len(ps._git_commit(repo)) == 40, "untracked output is not a modification of the code"


def test_an_edited_script_does_make_it_dirty(repo):
    (repo / "step.py").write_text("x = 2\n")
    assert ps._git_commit(repo).endswith("-dirty")


def test_the_record_names_the_caller_not_the_entry_point(tmp_path):
    """``provenance`` is called from the step, so the step's file is what the record has to name."""
    out = tmp_path / "fig.pdf"
    record = ps.provenance(out, data=[], rows=None, seed=None, extra=None, size=None)
    assert record["script"] == str(Path(__file__).resolve())
