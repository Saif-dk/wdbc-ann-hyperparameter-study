"""Tests for src/baselines.py (classical comparison models).

Run from the repo root:  python -m pytest
"""
import copy
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from src.baselines import (
    MODELS, SklearnTrialEvaluator, _run_fold_sklearn, cross_validate_sklearn,
    cross_validate_sklearn_proba, make_estimator,
)
from src.data import load_raw_data
from src.threshold import evaluate_thresholds
from src.train import _cv_splits
from src.tuning import grid_search, random_search
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config():
    cfg = copy.deepcopy(load_config(str(ROOT / "config.yaml")))
    cfg["data"]["source"] = "sklearn"
    cfg["seed"] = 4
    cfg["evaluation"].update(cv_folds=3, cv_repeats=2, inner_val_fraction=0.2, n_jobs=1)
    return cfg


@pytest.fixture(scope="module")
def data(config):
    return load_raw_data(config)


# ---------- configuration consistency ----------

def test_config_defaults_are_inside_their_search_spaces(config):
    blocks = config["baselines"]["models"]
    assert set(blocks) == set(MODELS)
    for name, block in blocks.items():
        assert set(block["default"]) == set(block["search_space"]), name
        for factor, value in block["default"].items():
            assert value in block["search_space"][factor], (name, factor)      # default is one of the grid points
        make_estimator(name, block["default"], seed=0)                        # and it builds


def test_make_estimator_types_and_errors():
    assert isinstance(make_estimator("logreg", {"C": 1.0}, 0), LogisticRegression)
    svm = make_estimator("svm", {"C": 1.0, "gamma": "scale"}, 0)
    assert isinstance(svm, CalibratedClassifierCV) and svm.estimator.kernel == "rbf"
    rf = make_estimator("random_forest", {"n_estimators": 10, "max_depth": 0, "max_features": "sqrt", "min_samples_leaf": 1}, 0)
    assert isinstance(rf, RandomForestClassifier) and rf.max_depth is None          # 0 means no limit
    rf4 = make_estimator("random_forest", {"n_estimators": 10, "max_depth": 4, "max_features": 0.5, "min_samples_leaf": 3}, 0)
    assert rf4.max_depth == 4 and rf4.max_features == 0.5
    gb = make_estimator("gradient_boosting", {"n_estimators": 5, "learning_rate": 0.1, "max_depth": 2, "subsample": 0.7}, 0)
    assert isinstance(gb, GradientBoostingClassifier)
    with pytest.raises(ValueError):
        make_estimator("banana", {}, 0)


# ---------- cross-validation ----------

def test_output_format_and_reproducibility(data, config):
    X, y = data
    a = cross_validate_sklearn("logreg", {"C": 1.0}, X, y, config)
    b = cross_validate_sklearn("logreg", {"C": 1.0}, X, y, config)
    assert len(a) == 6 and a.equals(b)
    assert {"accuracy", "recall", "f1", "roc_auc", "fn", "fp", "repeat", "fold"} <= set(a.columns)
    assert a["accuracy"].between(0, 1).all() and a["accuracy"].mean() > 0.9          # logistic regression is strong on WDBC


def test_parallel_matches_serial(data, config):
    X, y = data
    s = cross_validate_sklearn("logreg", {"C": 1.0}, X, y, config, n_jobs=1)
    p = cross_validate_sklearn("logreg", {"C": 1.0}, X, y, config, n_jobs=2)
    assert np.allclose(s.to_numpy(dtype=float), p.to_numpy(dtype=float))


def test_proba_table_uses_the_same_folds_as_the_ann(data, config):
    X, y = data
    preds = cross_validate_sklearn_proba("logreg", {"C": 1.0}, X, y, config)
    assert set(preds["split"]) == {"test"} and preds["proba"].between(0, 1).all()
    for rep in range(2):                                          # every sample tested once per repeat
        assert sorted(preds[preds["repeat"] == rep]["row"]) == list(range(len(X)))
    # fold membership is identical to the splits used by the ANN code
    for rep, fold, _, test_idx in _cv_splits(X, y, config):
        got = preds[(preds["repeat"] == rep) & (preds["fold"] == fold)]["row"].to_numpy()
        assert sorted(got) == sorted(test_idx)
    assert (preds["y_true"].to_numpy() == y.to_numpy()[preds["row"].to_numpy()]).all()


def test_threshold_half_matches_metrics_version(data, config):
    X, y = data
    ref = cross_validate_sklearn("logreg", {"C": 1.0}, X, y, config)
    got = evaluate_thresholds(cross_validate_sklearn_proba("logreg", {"C": 1.0}, X, y, config), [0.5])
    assert np.allclose(got["accuracy"], ref["accuracy"]) and (got["fn"].to_numpy() == ref["fn"].to_numpy()).all()


@pytest.mark.parametrize("train_on", ["full", "inner"])
def test_predictions_do_not_depend_on_test_labels(data, config, train_on):
    X, y = data
    _, _, train_idx, test_idx = next(_cv_splits(X, y, config))
    spec = {"name": "logreg", "params": {"C": 1.0}}
    a = _run_fold_sklearn(spec, X, y, train_idx, test_idx, config, 0, 0, 7, train_on=train_on)
    y_bad = y.copy()
    y_bad.iloc[test_idx] = 1 - y_bad.iloc[test_idx]                  # destroy the held-out labels
    b = _run_fold_sklearn(spec, X, y_bad, train_idx, test_idx, config, 0, 0, 7, train_on=train_on)
    assert np.allclose(a["p_test"], b["p_test"])


def test_train_on_inner_uses_fewer_samples(data, config):
    X, y = data
    _, _, train_idx, test_idx = next(_cv_splits(X, y, config))
    spec = {"name": "logreg", "params": {"C": 1.0}}
    full = _run_fold_sklearn(spec, X, y, train_idx, test_idx, config, 0, 0, 7, train_on="full")
    inner = _run_fold_sklearn(spec, X, y, train_idx, test_idx, config, 0, 0, 7, train_on="inner")
    assert not np.allclose(full["p_test"], inner["p_test"])           # different training samples
    with pytest.raises(ValueError):
        _run_fold_sklearn(spec, X, y, train_idx, test_idx, config, 0, 0, 7, train_on="banana")


def test_all_models_run(data, config):
    X, y = data
    cfg = copy.deepcopy(config)
    cfg["evaluation"].update(cv_folds=2, cv_repeats=1)
    for name, block in cfg["baselines"]["models"].items():
        params = dict(block["default"])
        if name in ("random_forest", "gradient_boosting"):
            params["n_estimators"] = 10                                 # keep the test fast
        df = cross_validate_sklearn(name, params, X, y, cfg)
        assert len(df) == 2 and df["accuracy"].mean() > 0.85, name


# ---------- tuning integration ----------

def test_evaluator_works_with_the_search_functions(data, config):
    X, y = data
    ev = SklearnTrialEvaluator("logreg", X, y, config, cv_folds=3, cv_repeats=1)
    space = {"C": [0.0001, 0.01, 1.0, 100.0]}
    g = grid_search(space, ev)
    assert g["n_trials"] == 4 and ev.n_computed == 4
    assert g["best_params"]["C"] != 0.0001                              # a tiny C underfits
    r = random_search(space, ev, n_trials=3, seed=0)
    assert ev.n_computed == 4 and r["n_trials"] == 3                    # cache: no new computation
    assert ev({"C": 1.0})["seconds"] > 0 and config["evaluation"]["cv_folds"] == 3   # base config untouched by the override
