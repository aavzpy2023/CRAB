"""Step 18: a new run replaces the published model only when somebody says so, and then completely."""
import json

import pytest

from app.training.modules.steps import MODELS, RUNS, publication_notice, published_launch
from app.training.s18_publish_run import main

SCORES = "model,cv_f1,threshold,f1\nxgboost,{f1},{cutoff},{f1}\n"


def make_launch(name, cutoff):
    full = RUNS / name / "full"
    (full / "models").mkdir(parents=True)
    (full / "run_config.json").write_text("{}")
    (full / "results.csv").write_text(SCORES.format(f1=0.95, cutoff=cutoff))
    (full / "models" / "xgboost_booster.pkl").write_bytes(name.encode())
    (full / "models" / "xgboost_booster.json").write_text(json.dumps({"threshold": cutoff, "seed": 2027}))
    return RUNS / name


@pytest.fixture
def launches(tmp_path, monkeypatch):
    """A published run and a newer one, in a folder shaped like ``backend/``."""
    monkeypatch.chdir(tmp_path)
    MODELS.mkdir(parents=True)
    old, new = make_launch("20260101_0000", 0.4), make_launch("20260202_0000", 0.6)
    assert main(["--run", str(old), "--yes"]) == 0
    return old, new


def test_publishing_moves_the_model_its_cutoff_and_the_name_together(launches):
    _, new = launches
    assert main(["--run", str(new / "full"), "--yes"]) == 0  # the phase folder is accepted too
    card = json.loads((MODELS / "Bacteria.json").read_text())
    assert (MODELS / "Bacteria.pkl").read_bytes() == b"20260202_0000"
    assert (card["threshold"], card["run"], card["organism"]) == (0.6, "20260202_0000", "Bacteria")
    inventory = (new / "s15_artifact_inventory" / "artifacts_inventory.csv").read_text()
    assert "from run 20260202_0000" in inventory  # written after the card, so it names the new run


def test_nothing_is_published_without_an_answer(launches, monkeypatch):
    monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
    with pytest.raises(SystemExit, match="Nothing published"):
        main(["--run", str(launches[1])])
    assert published_launch() == "20260101_0000"


def test_a_training_says_when_its_run_is_not_the_published_one(launches):
    old, new = launches
    assert publication_notice(old) == ""
    assert "20260101_0000" in publication_notice(new) and "s18_publish_run" in publication_notice(new)
    assert publication_notice(RUNS / "20260303_0000") == ""  # stopped before a full model existed


def test_a_run_that_did_not_finish_cannot_be_published(launches):
    (launches[1] / "full" / "run_config.json").unlink()
    with pytest.raises(SystemExit):
        main(["--run", str(launches[1]), "--yes"])
    assert published_launch() == "20260101_0000"
