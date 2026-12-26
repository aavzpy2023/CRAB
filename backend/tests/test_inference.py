import pytest
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch, ANY
from main import app
client = TestClient(app)

def test_extract_3mers_rna_biological_normalization():
    from app.utils.feature_extraction import extract_3mers, KMER_KEYS
    # Arrange: RNA sequence with Uracil
    sequence = "GUGAUU"
    # Act
    features = extract_3mers(sequence)
    # Assert: Should dynamically normalize and match DNA keys 'GTG' and 'ATT'
    idx_gtg = KMER_KEYS.index("GTG")
    idx_att = KMER_KEYS.index("ATT")
    assert features[idx_gtg] == 0.5
    assert features[idx_att] == 0.5
    assert sum(features) == 1.0

@pytest.fixture
def mock_model():
    """Creates a mock model mimicking xgboost interface."""
    model = MagicMock()
    model.predict.return_value = [0.53]  # P(ncRNA) below the 0.546569 cutoff -> coding
    return model

def test_predict_endpoint_no_model():
    """Validates 503 error if the model is missing from app state."""
    app.state.model = None
    app.state.threshold = None
    payload = {
        "records": [{"header": "seq1", "sequence": "ACGU", "length": 4}]
    }
    response = client.post("/api/v1/fasta/predict", json=payload)
    assert response.status_code == 503
    assert "Model not loaded" in response.json()["detail"]

def test_predict_endpoint_success(mock_model):
    """Validates successful prediction workflow with a mock model."""
    app.state.model = mock_model
    app.state.threshold = 0.546569037437439
    payload = {
        "records": [{"header": "seq1", "sequence": "ACGU", "length": 4}]
    }
    with patch("main.extract_3mers", return_value=[0.0] * 64) as mock_extract, \
         patch("main.xgb") as mock_xgb:
        mock_xgb.DMatrix.return_value = MagicMock()
        response = client.post("/api/v1/fasta/predict", json=payload)
        
        assert response.status_code == 200
        data = response.json()
        assert data["model_version"] == "v1.0.0"
        assert data["results"][0]["prediction"] == 1
        assert data["results"][0]["probability"] == 0.53
        assert data["results"][0]["sequence"] == "ACGU"
        assert data["results"][0]["classification"] == "coding"
        mock_extract.assert_called_once_with("ACGU", ANY)


def test_predict_refuses_a_model_with_no_declared_cutoff(mock_model):
    """A loaded model without its sidecar must not be labelled on a borrowed cutoff."""
    app.state.model = mock_model
    app.state.threshold = None
    payload = {"records": [{"header": "seq1", "sequence": "ACGU", "length": 4}]}
    response = client.post("/api/v1/fasta/predict", json=payload)
    assert response.status_code == 503
    assert "cutoff" in response.json()["detail"]


def test_the_cutoff_applied_is_the_one_the_model_declares(mock_model):
    """The same score flips label when the model declares a different cutoff."""
    app.state.model = mock_model  # predicts P(ncRNA) = 0.53
    payload = {"records": [{"header": "seq1", "sequence": "ACGU", "length": 4}]}
    with patch("main.extract_3mers", return_value=[0.0] * 64), patch("main.xgb") as mock_xgb:
        mock_xgb.DMatrix.return_value = MagicMock()

        app.state.threshold = 0.546569037437439  # 0.53 below -> coding
        assert client.post("/api/v1/fasta/predict", json=payload).json()["results"][0][
            "classification"] == "coding"

        app.state.threshold = 0.4  # 0.53 above -> non-coding
        assert client.post("/api/v1/fasta/predict", json=payload).json()["results"][0][
            "classification"] == "non-coding"


def test_a_confident_coding_score_survives_the_response(mock_model):
    """P(ncRNA) of a confident coding call runs to 1e-12. Rounded to four decimals it
    became 0.0, which the results page read as a failed prediction and hid, taking the
    sequence out of the ZIP export as well."""
    mock_model.predict.return_value = [1.9108356390240555e-12]
    app.state.model = mock_model
    app.state.threshold = 0.48886674642562866
    payload = {"records": [{"header": "seq1", "sequence": "ACGU", "length": 4}]}
    with patch("main.extract_3mers", return_value=[0.0] * 64), patch("main.xgb") as mock_xgb:
        mock_xgb.DMatrix.return_value = MagicMock()
        result = client.post("/api/v1/fasta/predict", json=payload).json()["results"][0]
    assert result["probability"] > 0
    assert result["probability"] == pytest.approx(1.9108356390240555e-12)
    assert result["classification"] == "coding"


def test_inference_endpoint_keeps_a_tiny_probability(mock_model):
    """The same contract on the endpoint the web client calls."""
    mock_model.predict.return_value = [1.089511533791665e-05]
    app.state.model = mock_model
    app.state.threshold = 0.48886674642562866
    fasta = b">seq1\nACGTACGTAC\n"
    with patch("main.extract_3mers", return_value=[0.0] * 64), patch("main.xgb") as mock_xgb:
        mock_xgb.DMatrix.return_value = MagicMock()
        response = client.post("/api/inference", files={"file": ("s.fasta", fasta)})
    prediction = response.json()["predictions"][0]
    assert prediction["probability"] == pytest.approx(1.089511533791665e-05)
    assert prediction["classification"] == "coding_protein"


def test_models_endpoint_reports_each_cutoff():
    body = client.get("/api/v1/models").json()
    assert "Bacteria" in body["models"]
    assert body["thresholds"]["Bacteria"] == pytest.approx(0.48886674642562866)


def test_models_endpoint_hides_the_models_kept_but_not_served():
    """``old_Bacteria.pkl`` is on disk and must not be offered: its Youden cutoff is
    not the threshold the study reports, and a user picking it would score with that."""
    from pathlib import Path

    models = Path(__file__).resolve().parents[1] / "app" / "models"
    assert (models / "old_Bacteria.pkl").exists()
    body = client.get("/api/v1/models").json()
    assert "old_Bacteria" not in body["models"]
    assert "old_Bacteria" not in body["thresholds"]
