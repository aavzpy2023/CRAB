import json
from pathlib import Path
from typing import Any, Dict, Optional

import joblib


class MissingThresholdError(RuntimeError):
    """A model was found but does not declare the cutoff its scores must be read with."""


def load_model(path: str) -> Optional[Any]:
    """Loads a joblib/pickle model from the specified path."""
    model_path = Path(path)
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def sidecar_path(model_path: str | Path) -> Path:
    """The ``<model>.json`` that travels with a model file."""
    return Path(model_path).with_suffix(".json")


def load_metadata(model_path: str | Path) -> Dict[str, Any]:
    """Reads the sidecar describing how to read one model's output.

    Raises rather than falling back to a default: each model scores on its own
    scale, so applying another model's cutoff silently mislabels every sequence.
    """
    side = sidecar_path(model_path)
    if not side.is_file():
        raise MissingThresholdError(
            f"{Path(model_path).name} ships no {side.name}; every model must declare its own cutoff"
        )
    try:
        meta = json.loads(side.read_text())
    except json.JSONDecodeError as exc:
        raise MissingThresholdError(f"{side.name} is not valid JSON: {exc}") from exc
    threshold = meta.get("threshold") if isinstance(meta, dict) else None
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise MissingThresholdError(f"{side.name} declares no numeric 'threshold'")
    return meta


def write_metadata(model_path: str | Path, threshold: float, **extra: Any) -> Path:
    """Writes the sidecar for a model that was just saved."""
    side = sidecar_path(model_path)
    side.write_text(json.dumps({"threshold": float(threshold), **extra}, indent=2) + "\n")
    return side
