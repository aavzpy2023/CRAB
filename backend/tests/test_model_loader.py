import json

import joblib
import pytest

from app.utils.model_loader import (
    MissingThresholdError, load_metadata, sidecar_path, write_metadata,
)


def _model_file(tmp_path):
    path = tmp_path / "Organism.pkl"
    joblib.dump({"dummy": True}, path)
    return path


def test_sidecar_is_the_model_name_with_a_json_suffix(tmp_path):
    assert sidecar_path(tmp_path / "Bacteria.pkl").name == "Bacteria.json"
    assert sidecar_path(tmp_path / "m.joblib").name == "m.json"


def test_round_trip(tmp_path):
    path = _model_file(tmp_path)
    write_metadata(path, 0.6351, positive_class="ncRNA")
    meta = load_metadata(path)
    assert meta["threshold"] == pytest.approx(0.6351)
    assert meta["positive_class"] == "ncRNA"


def test_a_missing_sidecar_raises_instead_of_defaulting(tmp_path):
    """The whole point: no model may inherit another model's cutoff silently."""
    path = _model_file(tmp_path)
    with pytest.raises(MissingThresholdError, match="ships no Organism.json"):
        load_metadata(path)


@pytest.mark.parametrize("payload", ['{"threshold": "0.5"}', '{"threshold": true}', "{}", "[]"])
def test_a_sidecar_without_a_numeric_threshold_raises(tmp_path, payload):
    path = _model_file(tmp_path)
    sidecar_path(path).write_text(payload)
    with pytest.raises(MissingThresholdError, match="no numeric 'threshold'"):
        load_metadata(path)


def test_broken_json_raises(tmp_path):
    path = _model_file(tmp_path)
    sidecar_path(path).write_text("{not json")
    with pytest.raises(MissingThresholdError, match="not valid JSON"):
        load_metadata(path)


def test_the_shipped_bacteria_model_declares_its_cutoff():
    """Regression: the deployed model must stay servable."""
    meta = load_metadata("app/models/Bacteria.pkl")
    assert meta["threshold"] == pytest.approx(0.48886674642562866)
    assert meta["positive_class"] == "ncRNA"
