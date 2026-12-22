"""Recompute each run's cutoff and metrics from the saved OOF scores, without the project's code.

Brute force over every distinct score: no curve library, no shared helper, so a bug in
tuning.cutoffs_from_scores cannot hide here.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np


def best_cutoff(y, scores, objective):
    """Scan every midpoint between consecutive distinct scores plus the extremes."""
    order = np.argsort(scores, kind="mergesort")
    s, yy = scores[order], y[order]
    pos_total, neg_total = yy.sum(), len(yy) - yy.sum()
    # Sweep the cutoff upward: everything above the cutoff is predicted positive.
    tp = pos_total
    fp = neg_total
    best = (-np.inf, None)
    cuts = np.concatenate([[np.nextafter(s[0], -np.inf)], s])
    i = 0
    for cut in cuts:
        while i < len(s) and s[i] <= cut:
            if yy[i] == 1:
                tp -= 1
            else:
                fp -= 1
            i += 1
        fn = pos_total - tp
        if objective == "f1":
            value = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        else:  # youden = sensitivity + specificity - 1
            value = (tp / pos_total if pos_total else 0) - (fp / neg_total if neg_total else 0)
        if value > best[0] + 1e-15:
            best = (value, cut)
    return best[1], best[0]


def metrics_at(y, scores, cut):
    pred = (scores > cut).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def main(run_dir):
    run = Path(run_dir)
    reported = {r["model"]: r for r in csv.DictReader(open(run / "results.csv"))}
    out = {}
    for npz in sorted((run / "oof").glob("*.npz")):
        name = npz.stem
        data = np.load(npz)
        y, scores = data["y"], data["scores"]
        f1_cut, f1_val = best_cutoff(y, scores, "f1")
        j_cut, j_val = best_cutoff(y, scores, "youden")
        row = reported.get(name, {})
        out[name] = {
            "n_oof": int(len(y)), "positives": int(y.sum()),
            "reported_threshold": float(row.get("threshold", "nan")),
            "recomputed_threshold": float(f1_cut),
            "oof_f1_at_recomputed": f1_val,
            "oof_f1_at_reported": metrics_at(y, scores, float(row["threshold"]))["f1"] if row else None,
            "reported_threshold_youden": float(row.get("threshold_youden", "nan")),
            "recomputed_threshold_youden": float(j_cut),
            "youden_value": j_val,
        }
        same = (out[name]["oof_f1_at_reported"] or 0) >= f1_val - 1e-9
        out[name]["verdict"] = "PASS" if same else "FAIL"
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
