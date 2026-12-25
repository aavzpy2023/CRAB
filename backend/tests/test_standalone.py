import hashlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

# The CLI is not importable as a package: it ships inside standalone.zip and is loaded
# here from its path in the repository, anchored to this file so the suite's working
# directory cannot decide whether the test runs.
SCRIPT = Path(__file__).resolve().parents[2] / "standalone" / "crab_standalone.py"


def load_script():
    spec = importlib.util.spec_from_file_location("crab_standalone", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    # Registered so that patch("crab_standalone....") can find it by name.
    sys.modules["crab_standalone"] = mod
    spec.loader.exec_module(mod)
    return mod


crab_standalone = load_script()


def write_model(tmp_path: Path, threshold: float | None, *, sidecar: bool = True) -> Path:
    """A model file with the sidecar the CLI insists on."""
    tmp_path.mkdir(parents=True, exist_ok=True)
    model = tmp_path / "dummy_model.pkl"
    model.touch()
    if sidecar:
        payload: dict = {"positive_class": "ncRNA"}
        if threshold is not None:
            payload["threshold"] = threshold
        model.with_suffix(".json").write_text(json.dumps(payload), encoding="utf-8")
    return model


@patch("crab_standalone.joblib.load")
def test_standalone_main(mock_joblib_load, tmp_path):
    # Arrange
    mock_model = MagicMock()
    # Provide synthetic probabilities bypassing real XGBoost inference
    mock_model.predict.return_value = [0.15, 0.85]
    mock_joblib_load.return_value = mock_model

    fasta_file = tmp_path / "test.fasta"
    fasta_file.write_text(">seq1\nACGU\n>seq2\nGCUA")

    out_dir = tmp_path / "output"
    dummy_model = write_model(tmp_path, 0.5)

    test_args = [
        "crab_standalone.py",
        "-p", str(fasta_file),
        "-o", str(out_dir),
        "-m", str(dummy_model)
    ]

    # Act
    with patch.object(sys, "argv", test_args):
        crab_standalone.main()

    # Assert
    csv_file = out_dir / "predictions.csv"
    assert csv_file.exists()

    df = pd.read_csv(csv_file)
    expected_columns = [
        "seq_id",
        "probabilidad_ncRNA",
        "prediccion_label",
    ]
    assert list(df.columns) == expected_columns
    assert len(df) == 2

    # Verify inference mapping rules and ID extraction
    assert df.iloc[0]["seq_id"] == "seq1"
    assert df.iloc[1]["seq_id"] == "seq2"

    assert df.iloc[0]["prediccion_label"] == "coding_protein"
    assert df.iloc[1]["prediccion_label"] == "ncRNA"


@patch("crab_standalone.joblib.load")
def test_the_label_follows_the_sidecar_cutoff_not_a_constant(mock_joblib_load, tmp_path):
    """The same score must flip sides when the sidecar declares a different cutoff.

    The bundle used to carry the cutoff as a literal, so a model shipped with another
    threshold was scored with the old one and every sequence was mislabelled in silence.
    """
    mock_model = MagicMock()
    mock_model.predict.return_value = [0.60]
    mock_joblib_load.return_value = mock_model

    records = [("seq1", "ACGT")]

    low = write_model(tmp_path / "low", 0.50)
    high = write_model(tmp_path / "high", 0.70)

    assert crab_standalone.run_inference(records, str(low))[0]["prediccion_label"] == "ncRNA"
    assert crab_standalone.run_inference(records, str(high))[0]["prediccion_label"] == "coding_protein"


@pytest.mark.parametrize(
    "threshold, sidecar",
    [(None, True), (None, False)],
    ids=["sidecar without a numeric threshold", "no sidecar at all"],
)
def test_a_model_that_declares_no_cutoff_is_refused(tmp_path, threshold, sidecar):
    model = write_model(tmp_path, threshold, sidecar=sidecar)
    with pytest.raises(crab_standalone.MissingThresholdError):
        crab_standalone.run_inference([("seq1", "ACGT")], str(model))


def test_the_published_bundle_ships_the_repositorys_model():
    """standalone.zip is derived, not hand-made.

    It shipped the October model for two months because nothing compared the two: the
    zip was a committed binary with no builder. Rebuild it with standalone/build_zip.py.
    """
    root = Path(__file__).resolve().parents[2]
    bundle = root / "frontend" / "public" / "standalone.zip"
    model = root / "backend" / "app" / "models" / "Bacteria.pkl"
    sidecar = root / "backend" / "app" / "models" / "Bacteria.json"

    with zipfile.ZipFile(bundle) as zipf:
        names = set(zipf.namelist())
        assert "standalone/Bacteria.pkl" in names
        assert "standalone/Bacteria.json" in names, "a model without its cutoff cannot be scored"
        shipped = zipf.read("standalone/Bacteria.pkl")
        shipped_meta = json.loads(zipf.read("standalone/Bacteria.json"))
        shipped_cli = zipf.read("standalone/crab_standalone.py")

    assert hashlib.sha256(shipped).hexdigest() == hashlib.sha256(model.read_bytes()).hexdigest()
    assert shipped_meta == json.loads(sidecar.read_text(encoding="utf-8"))
    assert shipped_cli == SCRIPT.read_bytes()
