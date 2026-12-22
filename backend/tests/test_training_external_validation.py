"""Step 7: which model it scores, and what it can score.

Both tests here come from the round-2 audit of app/training and both describe defects that are not
fixed yet, so they are strict xfail: the day one is fixed the suite says so instead of staying quiet.
"""
import joblib
import numpy as np
import pandas as pd
import pytest

from app.training.modules.dataset import FEATURE_COLUMNS
from app.utils.model_loader import write_metadata


@pytest.mark.xfail(strict=True, reason="audit r2 F2: find_model takes the first *.joblib "
                                       "alphabetically, not the run's winner; fix plan r2 section 7")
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


@pytest.mark.xfail(strict=True, reason="audit r2 F3: decision_scores cannot read a raw xgboost "
                                       "Booster, which is what the deployed models are; "
                                       "fix plan r2 section 8")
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
