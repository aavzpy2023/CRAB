import numpy as np
import pytest

from app.training.dataset import split_xy
from app.training.evaluation import decision_scores, evaluate
from app.training.models import MODEL_NAMES, get_model_specs
from app.training.tuning import fit_best, tune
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


def test_default_n_jobs_leaves_two_threads_for_the_system(monkeypatch):
    from app.training import tuning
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
    from app.training.tuning import edge_params, extend_grid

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
    from app.training.tuning import oof_threshold

    X, y, groups = data
    for name in ("random_forest", "svm"):
        spec = light_specs(names=[name])[name]
        best = tune(spec, X, y, groups, cv=3).best_params
        t = oof_threshold(spec, best, X, y, groups, cv=3)
        model = fit_best(spec, best, X, y, n_jobs=1)
        assert evaluate(model, X, y, t)["f1"] > 0.8


def test_oof_thresholds_returns_f1_and_youden_cutoffs(data):
    from app.training.tuning import oof_threshold, oof_thresholds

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
    from app.training.models import ModelSpec
    from sklearn.linear_model import LogisticRegression
    from app.training.tuning import oof_thresholds

    rng = np.random.default_rng(0)
    y = np.array([1] * 100 + [0] * 1900)
    X = rng.normal(size=(2000, 3)) + y[:, None] * 1.0
    import pandas as pd
    spec = ModelSpec("lr", LogisticRegression(), {"C": [1]})
    cuts = oof_thresholds(spec, {"C": 1}, pd.DataFrame(X), y, cv=3)
    assert cuts["f1"] > cuts["youden"]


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
