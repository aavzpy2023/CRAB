"""CRAB standalone inference CLI.

Ships inside frontend/public/standalone.zip, built by build_zip.py. It must not
import from app/: the bundle is unpacked on machines that hold no web stack, so
the pieces it shares with the API (3-mer extraction, the sidecar contract) are
duplicated here on purpose. Keep both sides in step:
app/utils/feature_extraction.py and app/utils/model_loader.py.
"""
import argparse
import itertools
import json
import sys
import warnings
from pathlib import Path

import joblib
import pandas as pd
import xgboost as xgb


class MissingThresholdError(RuntimeError):
    """A model was found but does not declare the cutoff its scores must be read with."""


def generate_kmers() -> list[str]:
    """Generates all 64 static 3-mer DNA combinations."""
    nucleotides = ["A", "C", "G", "T"]
    return ["".join(p) for p in itertools.product(nucleotides, repeat=3)]


def load_threshold(model_path: str) -> float:
    """Reads the cutoff from the ``<model>.json`` that travels with the model.

    Raises rather than falling back to a default: each model scores on its own
    scale, so applying another model's cutoff silently mislabels every sequence.
    """
    side = Path(model_path).with_suffix(".json")
    if not side.is_file():
        raise MissingThresholdError(
            f"{Path(model_path).name} ships no {side.name}; every model must declare its own cutoff"
        )
    try:
        meta = json.loads(side.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MissingThresholdError(f"{side.name} is not valid JSON: {exc}") from exc
    threshold = meta.get("threshold") if isinstance(meta, dict) else None
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise MissingThresholdError(f"{side.name} declares no numeric 'threshold'")
    return float(threshold)


def extract_features(sequence: str, kmers: list[str]) -> dict[str, float]:
    """Counts non-overlapping 3-mers (codons) and strictly normalizes them."""
    counts = {k: 0.0 for k in kmers}
    seq_len = len(sequence)
    if seq_len < 3:
        return counts

    trinucs = [sequence[i : i + 3] for i in range(0, seq_len - 2, 3)]
    total = len(trinucs)

    if total == 0:
        return counts

    for kmer in trinucs:
        if kmer in counts:
            counts[kmer] += 1.0

    for k in counts:
        counts[k] /= total

    return counts


def run_inference(records: list[tuple[str, str]], model_path: str) -> list[dict]:
    """Loads XGBoost model, runs prediction and applies the model's declared cutoff."""
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    threshold = load_threshold(model_path)

    print(f"[*] Loading model from {model_path}...")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        model = joblib.load(model_path)

    # The column order is the model's own, as the API does it: a model trained on
    # another ordering would otherwise be fed the features transposed.
    raw_cols = getattr(model, "feature_names", None)
    kmers = list(raw_cols) if isinstance(raw_cols, (list, tuple)) and raw_cols else generate_kmers()

    features_list = [extract_features(seq, kmers) for _, seq in records]
    df = pd.DataFrame(features_list, columns=kmers)
    dmatrix = xgb.DMatrix(df)

    print(f"[*] Running inference with cutoff {threshold}...")
    probs = model.predict(dmatrix)

    results = []
    for (header, seq), prob in zip(records, probs):
        p_ncrna = float(prob)
        classification = "ncRNA" if p_ncrna > threshold else "coding_protein"
        seq_id = header.split()[0] if header else "unknown"
        results.append(
            {
                "seq_id": seq_id,
                "probabilidad_ncRNA": round(p_ncrna, 4),
                "prediccion_label": classification,
            }
        )
    return results


def setup_argparse() -> argparse.Namespace:
    """
    Configures CLI arguments for the standalone inference script.
    """
    parser = argparse.ArgumentParser(description="CRAB Standalone Researcher CLI")
    parser.add_argument(
        "-p",
        "--path",
        required=True,
        help="Input FASTA file path",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output directory path",
    )
    parser.add_argument(
        "-m",
        "--model",
        default="Bacteria.pkl",
        help="Model file path (default: Bacteria.pkl); its <model>.json must sit beside it",
    )
    return parser.parse_args()


def parse_fasta_file(filepath: str):
    """
    Yields (header, sequence) tuples from a FASTA file.
    Automatically standardizes sequences to uppercase DNA (U -> T).
    Concatenates multi-line sequences safely.
    """
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"FASTA file not found: {filepath}")

    header = None
    seq_lines = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            if line.startswith(">"):
                if header is not None:
                    # Normalization: Upper case and RNA(U) to DNA(T) conversion
                    seq = "".join(seq_lines).upper().replace("U", "T")
                    yield header, seq
                header = line[1:].strip()
                seq_lines = []
            else:
                seq_lines.append(line)

        # Yield the final sequence record
        if header is not None:
            seq = "".join(seq_lines).upper().replace("U", "T")
            yield header, seq


def export_csv(results: list[dict], output_dir: str):
    """Exports inference results to predictions.csv in the given directory."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    csv_path = out_path / "predictions.csv"

    df = pd.DataFrame(results)
    df.to_csv(csv_path, index=False)
    print(f"[*] Results successfully written to {csv_path}")


def main():
    try:
        args = setup_argparse()
        print(f"[*] Starting standalone processing for: {args.path}")

        records = list(parse_fasta_file(args.path))
        print(f"[*] Parsed {len(records)} sequences successfully.")

        results = run_inference(records, args.model)
        print(f"[*] Inference completed for {len(results)} sequences.")

        export_csv(results, args.output)

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
