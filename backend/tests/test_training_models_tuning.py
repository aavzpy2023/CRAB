import numpy as np
import pytest

from app.training.modules.dataset import split_xy
from app.training.modules.evaluation import decision_scores, evaluate
from app.training.modules.models import MODEL_NAMES, get_model_specs
from app.training.modules.tuning import fit_best, tune
from tests.training_helpers import light_specs, synthetic_table


def test_registry_contains_the_three_models():
    assert set(get_model_specs()) == set(MODEL_NAMES) == {"xgboost", "random_forest", "svm"}


def test_every_grid_key_is_a_real_estimator_parameter():
    for spec in get_model_specs().values():
        valid = spec.estimator.get_params()
        assert set(spec.param_grid) <= set(valid), spec.name


def test_subset_and_unknown_model_names():
    assert list(get_model_specs(names=["svm"])) == ["svm"]
    with pytest.raises(ValueError, match="Unknown models"):
        get_model_specs(names=["knn"])


def test_seed_is_propagated_to_estimators():
    assert get_model_specs(seed=7)["random_forest"].estimator.random_state == 7
    assert get_model_specs(seed=7)["xgboost"].estimator.random_state == 7


@pytest.fixture(scope="module")
def data():
    return split_xy(synthetic_table(n_per_class=60))


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_tune_returns_a_grid_member_and_the_best_cv_score(data, name):
    X, y, groups = data
    spec = light_specs()[name]
    result = tune(spec, X, y, groups, cv=3, seed=0)
    for key, value in result.best_params.items():
        assert value in spec.param_grid[key]
    assert result.best_score == pytest.approx(result.cv_results["mean_test_score"].max())
    assert 0.5 < result.best_score <= 1.0
    assert len(result.cv_results) == int(np.prod([len(v) for v in spec.param_grid.values()]))


def test_random_search_limits_candidates(data):
    X, y, _ = data
    spec = get_model_specs(names=["random_forest"])["random_forest"]
    result = tune(spec, X, y, cv=3, n_iter=2, seed=0)
    assert len(result.cv_results) == 2


def test_tune_is_reproducible(data):
    X, y, groups = data
    spec = light_specs(names=["xgboost"])["xgboost"]
    a = tune(spec, X, y, groups, cv=3, seed=5)
    b = tune(spec, X, y, groups, cv=3, seed=5)
    assert a.best_params == b.best_params
    assert a.best_score == pytest.approx(b.best_score)


def test_fit_best_uses_params_without_mutating_the_spec(data):
    X, y, _ = data
    spec = light_specs(names=["random_forest"])["random_forest"]
    original = spec.estimator.get_params()["n_estimators"]
    model = fit_best(spec, {"n_estimators": 7, "max_depth": 3}, X, y)
    assert model.get_params()["n_estimators"] == 7
    assert spec.estimator.get_params()["n_estimators"] == original
    assert hasattr(model, "classes_")


class _StubModel:
    """predict -> [1,1,0,0,1], scores chosen so AUC is easy to compute by hand."""
    def predict(self, X):
        return np.array([1, 1, 0, 0, 1])

    def predict_proba(self, X):
        p = np.array([0.9, 0.8, 0.3, 0.6, 0.7])
        return np.column_stack([1 - p, p])


def test_evaluate_matches_hand_computed_metrics():
    y = np.array([1, 0, 0, 0, 1])
    m = evaluate(_StubModel(), None, y, threshold=0.65)
    # TP=2, FP=1, FN=0, TN=2
    assert m["accuracy"] == pytest.approx(4 / 5)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(1.0)
    assert m["f1"] == pytest.approx(0.8)
    assert m["mcc"] == pytest.approx((2 * 2 - 1 * 0) / np.sqrt(3 * 2 * 3 * 2))
    # positives 0.9 and 0.7 vs negatives 0.8, 0.3, 0.6: wins 3 + 2 of 6 pairs
    assert m["roc_auc"] == pytest.approx(5 / 6)


def test_decision_scores_falls_back_to_decision_function():
    class Margin:
        def decision_function(self, X):
            return np.array([-1.0, 2.0])
    assert decision_scores(Margin(), None).tolist() == [-1.0, 2.0]


def test_decision_scores_reads_a_raw_booster_as_a_probability():
    """Audit r3 R2: the published model is a Booster, and it was the one thing this could not read."""
    import pandas as pd
    import xgboost
    from app.training.modules.dataset import FEATURE_COLUMNS
    from app.training.modules.evaluation import default_threshold

    rows, rng = 40, np.random.default_rng(0)
    X = pd.DataFrame(rng.random((rows, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    y = (X["AAA"] > 0.5).astype(int).to_numpy()
    booster = xgboost.train({"objective": "binary:logistic", "max_depth": 2},
                            xgboost.DMatrix(X, label=y), num_boost_round=3)

    score = decision_scores(booster, X)
    assert score.shape == (rows,)
    assert ((score >= 0) & (score <= 1)).all(), "a Booster's output is P(ncRNA), not a margin"
    assert default_threshold(booster) == 0.5, "0 would threshold a probability as if it were a margin"


def test_a_model_that_emits_no_score_is_refused_by_name():
    with pytest.raises(TypeError, match="neither predict_proba nor decision_function"):
        decision_scores(object(), None)


def test_mcc_and_auc_drop_the_same_species():
    """Audit r3 F5: a 0.0 would average while the NaN beside it was skipped."""
    from app.training.modules.evaluation import external_metrics

    only_ncrna = external_metrics(np.array([1, 1, 1]), np.array([0.9, 0.8, 0.7]), np.array([1, 1, 1]))
    assert np.isnan(only_ncrna["mcc"]) and np.isnan(only_ncrna["auc"])
    assert only_ncrna["recall_ncRNA"] == pytest.approx(1.0)  # what the species can still report

    # Two classes present and one predicted: MCC is a real 0, not a missing value.
    flat = external_metrics(np.array([1, 0]), np.array([0.9, 0.8]), np.array([1, 1]))
    assert flat["mcc"] == pytest.approx(0.0) and not np.isnan(flat["auc"])


def test_default_n_jobs_leaves_two_threads_for_the_system(monkeypatch):
    from app.training.modules import tuning
    monkeypatch.setattr(tuning.os, "cpu_count", lambda: 48)
    assert tuning.default_n_jobs() == 46
    monkeypatch.setattr(tuning.os, "cpu_count", lambda: 2)
    assert tuning.default_n_jobs() == 1
    monkeypatch.setattr(tuning.os, "cpu_count", lambda: None)
    assert tuning.default_n_jobs() == 1


def test_fit_best_gives_threads_to_multithreaded_models_only(data):
    X, y, _ = data
    rf = fit_best(light_specs(names=["random_forest"])["random_forest"], {"n_estimators": 5}, X, y, n_jobs=3)
    assert rf.get_params()["n_jobs"] == 3
    svm = fit_best(light_specs(names=["svm"])["svm"], {"svc__C": 1}, X, y, n_jobs=3)
    assert "n_jobs" not in svm.get_params()


def test_edge_params_and_extend_grid():
    from app.training.modules.tuning import edge_params, extend_grid

    grid = {"C": [0.1, 1, 10], "depth": [None, 3, 6], "gamma": ["scale", 0.01, 0.1]}
    edges = edge_params(grid, {"C": 10, "depth": 3, "gamma": 0.01})
    assert edges == {"C": "upper", "depth": "lower", "gamma": "lower"}
    wider = extend_grid(grid, {"C": "upper", "gamma": "lower"})
    assert wider["C"][-1] == 20 and wider["gamma"][-1] == 0.005
    assert grid["C"] == [0.1, 1, 10]


def test_grid_widens_only_when_best_on_edge_and_below_min_f1(data):
    import dataclasses

    X, y, groups = data
    spec = dataclasses.replace(light_specs(names=["random_forest"])["random_forest"],
                               param_grid={"n_estimators": [2, 4]})
    strict = tune(spec, X, y, groups, cv=3, min_f1=1.01)
    lax = tune(spec, X, y, groups, cv=3, min_f1=0.0)
    assert lax.extended is False
    assert strict.extended is (len(strict.edge_params) > 0)


def test_oof_threshold_is_a_score_cutoff_that_separates_classes(data):
    from app.training.modules.tuning import oof_threshold

    X, y, groups = data
    for name in ("random_forest", "svm"):
        spec = light_specs(names=[name])[name]
        best = tune(spec, X, y, groups, cv=3).best_params
        t = oof_threshold(spec, best, X, y, groups, cv=3)
        model = fit_best(spec, best, X, y, n_jobs=1)
        assert evaluate(model, X, y, t)["f1"] > 0.8


def test_oof_thresholds_returns_f1_and_youden_cutoffs(data):
    from app.training.modules.tuning import oof_threshold, oof_thresholds

    X, y, groups = data
    spec = light_specs(names=["random_forest"])["random_forest"]
    best = tune(spec, X, y, groups, cv=3).best_params
    both = oof_thresholds(spec, best, X, y, groups, cv=3)
    assert set(both) == {"f1", "youden"}
    assert 0 < both["f1"] < 1 and 0 < both["youden"] < 1
    assert oof_threshold(spec, best, X, y, groups, cv=3) == both["f1"]
    model = fit_best(spec, best, X, y, n_jobs=1)
    m = evaluate(model, X, y, both["youden"])
    assert m["recall"] > 0.8 and m["precision"] > 0.8


def test_youden_cutoff_differs_from_f1_cutoff_when_imbalanced():
    from app.training.modules.models import ModelSpec
    from sklearn.linear_model import LogisticRegression
    from app.training.modules.tuning import oof_thresholds

    rng = np.random.default_rng(0)
    y = np.array([1] * 100 + [0] * 1900)
    X = rng.normal(size=(2000, 3)) + y[:, None] * 1.0
    import pandas as pd
    spec = ModelSpec("lr", LogisticRegression(), {"C": [1]})
    cuts = oof_thresholds(spec, {"C": 1}, pd.DataFrame(X), y, cv=3)
    assert cuts["f1"] > cuts["youden"]


def test_cutoff_captures_scores_equal_to_the_curve_threshold():
    """The cutoff is applied as ``score > cutoff`` everywhere, while the curves it comes
    from mean ``score >= t``; a tie exactly at the optimum must not fall on the wrong side."""
    from app.training.modules.tuning import cutoffs_from_scores

    y = np.array([0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.7, 0.7, 0.7])
    cuts = cutoffs_from_scores(y, scores)
    for key in ("f1", "youden"):
        assert ((scores > cuts[key]).astype(int) == y).all(), key


def test_cutoff_is_found_when_the_positive_class_is_rarer_than_the_top_percentile():
    """Regression: the cutoff used to be picked from quantiles 1-99 % of the scores.

    Below ~1 % prevalence that whole range sits inside the negative mass, so no candidate
    could reach the decision region and the cutoff pinned to the grid's upper edge, which
    capped precision at the prevalence ratio.
    """
    from sklearn.metrics import f1_score
    from app.training.modules.tuning import cutoffs_from_scores

    rng = np.random.default_rng(0)
    n_neg, n_pos = 200_000, 1_000  # 0.5 % positive
    y = np.r_[np.zeros(n_neg, dtype=int), np.ones(n_pos, dtype=int)]
    scores = np.r_[rng.beta(1, 60, n_neg), rng.beta(12, 3, n_pos)]

    cutoff = cutoffs_from_scores(y, scores)["f1"]
    reference = max(f1_score(y, scores > t) for t in np.quantile(scores, np.linspace(0.9, 0.9999, 400)))

    assert f1_score(y, scores > cutoff) >= reference - 1e-9
    assert cutoff > np.quantile(scores, 0.99)  # unreachable for the old candidate grid


def test_oof_thresholds_can_return_the_scores_it_used(data):
    from app.training.modules.tuning import oof_thresholds

    X, y, groups = data
    spec = light_specs(names=["random_forest"])["random_forest"]
    best = tune(spec, X, y, groups, cv=3).best_params
    both = oof_thresholds(spec, best, X, y, groups, cv=3, return_scores=True)
    assert both["scores"].shape == y.shape
    assert oof_thresholds(spec, best, X, y, groups, cv=3)["f1"] == both["f1"]


def test_class_balance_off_by_default_and_weights_each_model():
    plain = get_model_specs()
    assert "scale_pos_weight" not in plain["xgboost"].param_grid
    assert "class_weight" not in plain["random_forest"].param_grid

    auto = get_model_specs(class_balance="auto", pos_weight=130.0)
    assert auto["xgboost"].param_grid["scale_pos_weight"] == [130.0]
    assert auto["random_forest"].param_grid["class_weight"] == [{0: 1.0, 1: 130.0}]
    assert auto["svm"].param_grid["svc__class_weight"] == [{0: 1.0, 1: 130.0}]

    tune = get_model_specs(class_balance="tune", pos_weight=130.0)
    assert tune["xgboost"].param_grid["scale_pos_weight"] == [1.0, 130.0]
    assert tune["random_forest"].param_grid["class_weight"] == [None, {0: 1.0, 1: 130.0}]


def test_class_balance_rejects_bad_mode_and_missing_weight():
    with pytest.raises(ValueError, match="none, auto or tune"):
        get_model_specs(class_balance="balanced", pos_weight=2.0)
    with pytest.raises(ValueError, match="pos_weight"):
        get_model_specs(class_balance="auto")


def test_evaluate_reports_specificity_as_coding_recall():
    """The paper states specificity, so a run has to produce it, defined as TN / (TN + FP).

    Pinned on a hand-counted case rather than on a fitted model: 3 negatives, of which the stub calls
    one positive, gives 2/3. Also a reminder of why the number is weak on the imbalanced run, where
    true negatives outnumber everything else.
    """
    import numpy as np

    from app.training.modules.evaluation import evaluate

    class Stub:
        """Scores fixed by hand; the last negative is the one scored above the threshold."""

        def predict_proba(self, X):
            scores = np.array([0.9, 0.9, 0.1, 0.1, 0.8])
            return np.column_stack([1 - scores, scores])

    y = np.array([1, 1, 0, 0, 0])
    metrics = evaluate(Stub(), np.zeros((5, 1)), y, threshold=0.5)
    assert metrics["specificity"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(1.0)


def test_widening_never_proposes_a_value_a_parameter_cannot_take():
    """``subsample`` and ``colsample_bytree`` are fractions of the data: 1.0 is the end of the search.

    Doubling them gave 2.0, which XGBoost refuses, and the search scored those fits nan instead of
    stopping: a third of the widened grid dropped out of the comparison with only a warning.
    """
    from sklearn.model_selection import ParameterGrid

    from app.training.modules.models import get_model_specs
    from app.training.modules.tuning import edge_params, extend_grid

    grid = get_model_specs(names=["xgboost"])["xgboost"].param_grid
    best = {**{k: v[0] for k, v in grid.items()}, "subsample": 1.0, "colsample_bytree": 1.0}
    wider = extend_grid(grid, edge_params(grid, best))
    assert wider["subsample"] == grid["subsample"], "nothing lies beyond a fraction's upper bound"
    assert wider["colsample_bytree"] == grid["colsample_bytree"]
    for candidate in ParameterGrid(wider):
        assert 0 < candidate["subsample"] <= 1 and 0 < candidate["colsample_bytree"] <= 1


def test_a_grid_already_at_its_bounds_is_not_searched_twice():
    """When every edge is at its own bound there is no wider grid, so the hours are not paid again."""
    import dataclasses

    from app.training.modules.tuning import tune

    calls = []
    spec = dataclasses.replace(light_specs(names=["xgboost"])["xgboost"],
                               param_grid={"subsample": [0.8, 1.0], "n_estimators": [2]})
    X, y, _ = split_xy(synthetic_table(n_per_class=30, seed=4, n_groups=4))

    import app.training.modules.tuning as tuning_module

    original = tuning_module._search

    def counting_search(*args, **kwargs):
        calls.append(args[0].param_grid)
        return original(*args, **kwargs)

    tuning_module._search = counting_search
    try:
        result = tune(spec, X, y, None, cv=2, scoring="f1", seed=2027, n_jobs=1, min_f1=1.01)
    finally:
        tuning_module._search = original
    if result.best_params.get("subsample") == 1.0:
        assert len(calls) == 1, f"the same grid was searched twice: {calls}"
        assert result.extended is False


def test_the_widened_grid_reports_its_own_edges():
    """``grid_edges`` describes the first grid; a widened run must also say where its best landed."""
    import dataclasses

    from app.training.modules.tuning import tune

    spec = dataclasses.replace(light_specs(names=["random_forest"])["random_forest"],
                               param_grid={"n_estimators": [2, 4]})
    X, y, _ = split_xy(synthetic_table(n_per_class=30, seed=5, n_groups=4))
    result = tune(spec, X, y, None, cv=2, scoring="f1", seed=2027, n_jobs=1, min_f1=1.01)
    if result.extended:
        assert result.edge_params, "the edges that triggered the widening are kept"
        assert isinstance(result.edge_params_after, dict), "and the widened grid's own edges"
