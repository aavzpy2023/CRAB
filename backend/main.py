from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import ValidationError
import sys
from typing import List
from pathlib import Path
from contextlib import asynccontextmanager
from app.schemas.fasta import (
    SampleFastaResponse, FastaRecordDTO, 
    PredictionRequestDTO, PredictionResponseDTO, PredictionResultDTO
)
import itertools
import pandas as pd
try:
    import xgboost as xgb
except ImportError:
    xgb = None
from app.utils.fasta_parser import parse_fasta_bytes
from app.utils.model_loader import MissingThresholdError, load_metadata, load_model
from app.utils.feature_extraction import extract_3mers, KMER_KEYS

# A model outputs P(ncRNA) on its own scale, so its cutoff ships beside it in
# ``<model>.json`` and is loaded with it. There is deliberately no global default.

DNA_KMERS = [''.join(p) for p in itertools.product(['A', 'C', 'G', 'T'], repeat=3)]

# Kept in the model folder but never offered. ``old_Bacteria`` is the co-author's
# original predictor, and its Youden cutoff (0.546569) is not the threshold this
# work reports, so listing it would let a user score against a superseded one. The
# file stays on disk because her training script has not been recovered and it is
# the only artefact of it left here.
NOT_SERVED = frozenset({"old_Bacteria"})

def activate_model(app: FastAPI, path) -> None:
    """Loads a model together with the cutoff it must be read with.

    Both are assigned here and nowhere else, so the served model and the applied
    cutoff cannot drift apart. A model with no sidecar is left unloaded: the
    endpoints then answer 503 instead of labelling on a borrowed cutoff.
    """
    model = load_model(str(path))
    if model is None:
        return
    meta = load_metadata(path)
    app.state.model = model
    app.state.threshold = float(meta["threshold"])
    app.state.model_name = Path(path).stem


def _model_dir() -> Path:
    return Path(__file__).resolve().parent / "app" / "models"


def served_models(*patterns: str) -> List[Path]:
    """The model files the API offers, by glob pattern, each group sorted by name.

    ``NOT_SERVED`` is applied here alone, so the catalogue and the model activated at
    startup cannot disagree about what is on offer.
    """
    folder = _model_dir()
    if not folder.exists():
        return []
    found: List[Path] = []
    for pattern in patterns:
        # By stem, not by the path itself: the catalogue is keyed on the stem, and a
        # test may hand this a stand-in that only carries one.
        kept = (p for p in folder.glob(pattern) if p.stem not in NOT_SERVED)
        found.extend(sorted(kept, key=lambda p: p.stem))
    return found


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handles application startup and shutdown events."""
    candidates = served_models("*.pkl", "*.joblib")
    if candidates:
        try:
            activate_model(app, candidates[0])
        except MissingThresholdError as exc:
            print(f"WARNING: {candidates[0].name} not served: {exc}", file=sys.stderr)
    yield
    for attr in ("model", "threshold", "model_name"):
        if hasattr(app.state, attr):
            delattr(app.state, attr)

app = FastAPI(lifespan=lifespan)

@app.get("/api/v1/models")
def get_models():
    """Available models and, for each, the cutoff it is read with."""
    paths = served_models("*.pkl")
    thresholds = {}
    for path in paths:
        try:
            thresholds[path.stem] = load_metadata(path)["threshold"]
        except Exception:
            # Listing the catalogue must not fail because one sidecar is missing or
            # unreadable; null marks a model that is present but cannot be served.
            thresholds[path.stem] = None
    return {"models": [p.stem for p in paths], "thresholds": thresholds}

@app.get("/api/v1/fasta/sample", response_model=SampleFastaResponse)
def get_sample_fasta():
    """
    Returns a predefined sample FASTA file content for exploration.
    """
    base_dir = Path(__file__).resolve().parent
    sample_path = base_dir / "app" / "samples" / "sample.fasta"
    content = sample_path.read_text()
    
    records = []
    lines = content.splitlines()
    for i in range(0, len(lines), 2):
        header = lines[i].replace(">", "")
        seq = lines[i+1]
        records.append(FastaRecordDTO(
            header=header, 
            sequence=seq, 
            length=len(seq)
        ))
    
    return SampleFastaResponse(filename="sample.fasta", records=records)

@app.post("/api/v1/fasta/upload", response_model=List[FastaRecordDTO])
async def upload_fasta(file: UploadFile = File(...)):
    """
    Receives a .fasta file, parses it, and returns structured DTOs.
    """
    if not file.filename.lower().endswith((".fasta", ".fa")):
        raise HTTPException(status_code=400, detail="Invalid file extension")
    
    content = await file.read()
    try:
        return parse_fasta_bytes(content)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/api/v1/fasta/predict", response_model=PredictionResponseDTO)
async def predict_fasta(request: PredictionRequestDTO):
    """
    Executes ML inference on a list of FASTA records.
    """
    if not getattr(app.state, "model", None):
        raise HTTPException(status_code=503, detail="Model not loaded")
    if xgb is None:
        raise HTTPException(status_code=503, detail="XGBoost not installed")
    threshold = getattr(app.state, "threshold", None)
    if not isinstance(threshold, float):
        raise HTTPException(status_code=503, detail="Model has no declared cutoff")

    results = []
    for record in request.records:
        # Feature extraction: trinucleotide matrices
        raw_cols = getattr(app.state.model, "feature_names", None)
        has_cols = isinstance(raw_cols, (list, tuple)) and len(raw_cols) > 0
        cols = raw_cols if has_cols else DNA_KMERS
        features = extract_3mers(record.sequence, cols)
        dmatrix = xgb.DMatrix(pd.DataFrame([features], columns=cols))
        # The API exposes the raw model output, P(ncRNA).
        prob = float(app.state.model.predict(dmatrix)[0])
        pred = 0 if prob > threshold else 1
        classification = "coding" if pred == 1 else "non-coding"
        
        results.append(PredictionResultDTO(
            header=record.header,
            sequence=record.sequence,
            prediction=pred,
            probability=prob,
            classification=classification
        ))
    
    return PredictionResponseDTO(results=results, model_version="v1.0.0")

@app.post("/api/inference")
async def run_inference(
    file: UploadFile = File(...),
    organism: str = Form(default="")
):
    model_dir = _model_dir()
    selected = None
    if organism:
        for ext in ("", ".pkl", ".joblib"):
            cand = model_dir / f"{organism}{ext}"
            if cand.is_file():
                selected = cand
                break
    try:
        if selected:
            activate_model(app, selected)
        elif not getattr(app.state, "model", None):
            candidates = sorted(model_dir.glob("*.pkl")) + sorted(model_dir.glob("*.joblib"))
            if candidates:
                activate_model(app, candidates[0])
    except MissingThresholdError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    if not getattr(app.state, "model", None):
        raise HTTPException(status_code=503, detail="Model not loaded")
    threshold = getattr(app.state, "threshold", None)
    if not isinstance(threshold, float):
        raise HTTPException(status_code=503, detail="Model has no declared cutoff")
    if xgb is None:
        raise HTTPException(status_code=503, detail="XGBoost not installed")

    content = await file.read()
    try:
        records = parse_fasta_bytes(content)
    except ValidationError as e:
        raise HTTPException(status_code=400, detail=str(e))
    predictions = []
    if records:
        raw_cols = getattr(app.state.model, "feature_names", None)
        has_cols = isinstance(raw_cols, (list, tuple)) and len(raw_cols) > 0
        cols = raw_cols if has_cols else DNA_KMERS
        feature_rows = [extract_3mers(r.sequence, cols) for r in records]
        df = pd.DataFrame(feature_rows, columns=cols)
        dmatrix = xgb.DMatrix(df)
        probs = app.state.model.predict(dmatrix)
        for r, prob in zip(records, probs):
            # The API exposes the raw model output, P(ncRNA).
            p_val = float(prob)
            label = "ncRNA" if p_val > threshold else "coding_protein"
            predictions.append({
                "id": r.header,
                "sequence": r.sequence,
                "prediction": label,
                "classification": label,
                # Never round here: P(ncRNA) runs down to 1e-12 for a confident coding call,
                # and a rounded 0.0 reads as a failed prediction. The client formats it.
                "probability": p_val
            })

    return {
        "status": "success",
        "jobId": f"crab_{len(records)}",
        "organism": organism,
        "predictions": predictions
    }

@app.get("/api/requirements")
def get_requirements():
    return {
        "python_version": sys.version.split()[0],
        "framework": "FastAPI 0.110.0",
        "database": "SQLITE (Versión: N/A)",
        "proxy": "Nginx (Puerto 80)" if True else "Directo (Puerto 5173/8000)",
        "status": "¡Entorno moderno con pyproject.toml listo! 🚀"
    }
