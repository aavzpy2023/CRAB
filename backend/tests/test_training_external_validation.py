"""Step 7: which model it scores, what it can score, and what it reports.

The first two tests come from the round-2 audit of app/training. Both were strict xfail until the
round-3 fixes closed them, and they now guard the fixes: the model scored is the one results.csv
names, and the deployed Booster can be scored at all. The rest cover what the step reports, since the
External Validation section of the paper is refilled from its output and promises every metric named
there.
"""
import joblib
import numpy as np
import pandas as pd
import pytest

from app.training.modules.dataset import FEATURE_COLUMNS
from app.utils.model_loader import write_metadata


def test_the_model_scored_is_the_run_s_winner(tmp_path):
    """A phase 1 run holds three models; scoring the alphabetically first one scores a loser."""
    from app.training.s07_validate_external import find_model

    models = tmp_path / "models"
    models.mkdir()
    for name in ("random_forest", "xgboost"):
        joblib.dump({"stub": name}, models / f"{name}.joblib")
        write_metadata(models / f"{name}.joblib", 0.5)
    (tmp_path / "results.csv").write_text("model,cv_f1\nrandom_forest,0.90\nxgboost,0.99\n")
    (tmp_path / "run_config.json").write_text("{}")

    chosen, _ = find_model(tmp_path, None)
    assert chosen.stem == "xgboost", f"scored {chosen.stem}, which is not the run's winner"


def test_a_run_whose_estimators_were_cleaned_away_is_scored_through_its_booster(tmp_path):
    """Audit r3 R1: the *.joblib are git-ignored, so a replicator only ever has the Booster."""
    from app.training.s07_validate_external import find_model

    models = tmp_path / "models"
    models.mkdir()
    joblib.dump({"stub": "booster"}, models / "xgboost_booster.pkl")
    write_metadata(models / "xgboost_booster.pkl", 0.4889)

    chosen, threshold = find_model(tmp_path, None)
    assert chosen.name == "xgboost_booster.pkl"
    assert threshold == pytest.approx(0.4889), "the Booster's own sidecar carries the run's cutoff"


def test_a_run_with_no_model_at_all_is_refused(tmp_path):
    from app.training.s07_validate_external import find_model

    (tmp_path / "models").mkdir()
    with pytest.raises(SystemExit, match="did step 6 finish"):
        find_model(tmp_path, None)


def test_the_deployed_model_can_be_scored_on_the_external_set():
    """``s07 --model app/models/Bacteria.pkl`` is documented, and that file is a raw Booster.

    Without this the deployed model cannot be compared with a freshly trained one on the external
    set, which is the comparison that decides which model the paper describes.
    """
    from pathlib import Path

    from app.training.modules.evaluation import decision_scores
    from app.utils.model_loader import load_model

    path = Path("app/models/Bacteria.pkl")
    if not path.is_file():
        pytest.skip("deployed model not present")
    X = pd.DataFrame(np.full((3, len(FEATURE_COLUMNS)), 1 / 64.0), columns=FEATURE_COLUMNS)
    assert len(decision_scores(load_model(str(path)), X)) == 3


# --- What the step reports ----------------------------------------------------------------

from app.training.s07_validate_external import score_species  # noqa: E402

#: The metrics the manuscript's own text names, beyond the counts.
PROMISED = ("accuracy", "precision", "recall_ncRNA", "f1", "mcc", "auc")



def write_fasta(path, sequences):
    path.write_text("".join(f">{i}|species\n{seq}\n" for i, seq in enumerate(sequences)))
    return path


def coding_like(n):
    """Sequences with a stop codon at the end, which is what the real coding set looks like."""
    return ["ATG" + "GCA" * 40 + "TAA" for _ in range(n)]


def ncrna_like(n):
    return ["GGC" + "AUC" * 40 for _ in range(n)]


class ScoreByFirstCodon:
    """Calls a sequence ncRNA when its GCA frequency is low: separable, but not perfectly."""

    def __init__(self, noise=0.0):
        self.noise = noise

    def predict_proba(self, X):
        rng = np.random.default_rng(0)
        high = X["GCA"].to_numpy()
        score = np.clip(1.0 - high * 10 + rng.normal(0, self.noise, len(X)), 0.0, 1.0)
        return np.column_stack([1 - score, score])


def test_every_metric_the_section_promises_comes_out_with_its_confusion_counts(tmp_path):
    """Methods promises accuracy, precision, recall, F1, MCC and AUC; the table also lists TP-FP."""
    nc = write_fasta(tmp_path / "a.ncrna.fa", ncrna_like(12))
    cd = write_fasta(tmp_path / "a.cds.fa", coding_like(30))

    row = score_species(ScoreByFirstCodon(), 0.5, nc, cd)

    for metric in PROMISED:
        assert metric in row, metric
        assert not np.isnan(row[metric])
    assert row["tp"] + row["fn"] == row["n_ncRNA"] == 12
    assert row["tn"] + row["fp"] == row["n_coding"] == 30
    assert row["accuracy"] == pytest.approx((row["tp"] + row["tn"]) / 42)
    assert row["recall_ncRNA"] == pytest.approx(row["tp"] / 12)
    assert row["recall_coding"] == pytest.approx(row["tn"] / 30)


def test_the_auc_is_the_one_metric_the_cutoff_cannot_move(tmp_path):
    """It ranks the raw scores, so a species may score a poor F1 and a high AUC at once."""
    nc = write_fasta(tmp_path / "a.ncrna.fa", ncrna_like(10))
    cd = write_fasta(tmp_path / "a.cds.fa", coding_like(20))
    model = ScoreByFirstCodon(noise=0.3)

    low = score_species(model, 0.05, nc, cd)
    high = score_species(model, 0.95, nc, cd)

    assert low["auc"] == pytest.approx(high["auc"])
    assert low["f1"] != high["f1"]


def test_a_species_without_its_coding_file_reports_no_auc_instead_of_failing(tmp_path):
    """Four of the external species have no CDS download; the step still has to score the rest."""
    nc = write_fasta(tmp_path / "a.ncrna.fa", ncrna_like(8))

    row = score_species(ScoreByFirstCodon(), 0.5, nc, None)

    assert row["n_coding"] == 0 and row["tn"] == 0 and row["fp"] == 0
    assert np.isnan(row["auc"])  # one class only: a ranking metric has nothing to rank against
    assert np.isnan(row["recall_coding"])
