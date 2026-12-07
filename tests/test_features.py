"""Tests for src/features.py and its integration with the preprocessing and CV code.

Run from the repo root:  python -m pytest
"""
import copy
from pathlib import Path

import numpy as np
import pytest

import src.train as train
from src.data import build_preprocessor, load_raw_data
from src.features import CorrelationFilter, build_feature_step, selected_mask
from src.models import build_ann
from src.train import _cv_splits, _prepare_fold, cross_validate, fold_feature_masks
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config():
    cfg = copy.deepcopy(load_config(str(ROOT / "config.yaml")))
    cfg["data"]["source"] = "sklearn"
    cfg["seed"] = 2
    cfg["evaluation"].update(cv_folds=3, cv_repeats=1, inner_val_fraction=0.2, n_jobs=1)
    cfg["model"].update(hidden_layers=[6], activation="sigmoid", dropout=0.0, l2=0.0)
    cfg["training"].update(optimizer="adam", learning_rate=0.01, batch_size=32, max_epochs=5,
                           early_stopping_patience=2, pos_weight=None)
    cfg["preprocessing"] = {"pca_components": None, "feature_selection": "none", "n_features": None, "corr_threshold": 0.9}
    return cfg


@pytest.fixture(scope="module")
def data(config):
    return load_raw_data(config)


def with_method(config, method, **kw):
    cfg = copy.deepcopy(config)
    cfg["preprocessing"].update(feature_selection=method, **kw)
    return cfg


# ---------- synthetic data with planted structure ----------

@pytest.fixture(scope="module")
def planted():
    """30 columns: 0, 1, 2 informative (strong signal); 3 = copy of 0 + noise; the rest noise."""
    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, n)
    X = rng.normal(size=(n, 30))
    X[:, 0] += 3.0 * y
    X[:, 1] += 2.5 * y
    X[:, 2] += 2.0 * y
    X[:, 3] = X[:, 0] + 0.05 * rng.normal(size=n)       # almost a duplicate of column 0
    return X, y


# ---------- correlation filter ----------

def test_correlation_filter_drops_near_duplicate_only(planted):
    X, _ = planted
    f = CorrelationFilter(threshold=0.9).fit(X)
    mask = f.get_support()
    assert mask[0] != mask[3]                            # exactly one of the duplicated pair is dropped
    assert mask.sum() == 29 and mask[[1, 2]].all()       # nothing else is dropped
    assert f.transform(X).shape == (len(X), 29)


def test_correlation_filter_threshold_controls_how_much_is_dropped(data):
    X, _ = data
    kept = {t: CorrelationFilter(t).fit(X.to_numpy()).get_support().sum() for t in (0.99, 0.95, 0.9, 0.8)}
    assert kept[0.99] >= kept[0.95] >= kept[0.9] >= kept[0.8]
    assert kept[0.8] < kept[0.99] < 30
    assert CorrelationFilter(1.0).fit(X.to_numpy()).get_support().all()      # |r| can never exceed 1


def test_correlation_filter_leaves_no_pair_above_threshold(data):
    X = data[0].to_numpy()
    kept = X[:, CorrelationFilter(0.9).fit(X).get_support()]
    c = np.abs(np.corrcoef(kept, rowvar=False))
    np.fill_diagonal(c, 0)
    assert c.max() <= 0.9


# ---------- selectors find planted features ----------

@pytest.mark.parametrize("method", ["anova", "mi", "rf", "rfe"])
def test_supervised_selectors_find_the_informative_columns(planted, config, method):
    X, y = planted
    # columns 0, 1, 2 carry the signal and column 3 is a noisy copy of 0, so 4 columns are informative
    pre = build_preprocessor(with_method(config, method, n_features=4)).fit(X, y)
    mask = selected_mask(pre, 30)
    assert mask.sum() == 4
    assert set(np.where(mask)[0]) == {0, 1, 2, 3}


# ---------- pipeline construction ----------

@pytest.mark.parametrize("method", ["anova", "mi", "rf", "rfe", "pca"])
def test_output_dimension_equals_k(data, config, method):
    X, y = data
    out = build_preprocessor(with_method(config, method, n_features=5)).fit_transform(X.to_numpy(), y.to_numpy())
    assert out.shape == (len(X), 5)


def test_none_and_legacy_pca_and_errors(data, config):
    X, y = data
    assert build_preprocessor(config).fit_transform(X.to_numpy(), y.to_numpy()).shape[1] == 30
    legacy = copy.deepcopy(config)
    legacy["preprocessing"]["pca_components"] = 7
    assert build_preprocessor(legacy).fit_transform(X.to_numpy(), y.to_numpy()).shape[1] == 7
    with pytest.raises(ValueError):
        build_feature_step(with_method(config, "banana"))
    for bad_k in (None, 0, 2.5):
        with pytest.raises(ValueError):
            build_feature_step(with_method(config, "anova", n_features=bad_k))


def test_pca_has_no_selected_mask_and_masks_raise(data, config):
    X, y = data
    pre = build_preprocessor(with_method(config, "pca", n_features=4)).fit(X.to_numpy(), y.to_numpy())
    assert selected_mask(pre, 30) is None
    with pytest.raises(ValueError):
        fold_feature_masks(X, y, with_method(config, "pca", n_features=4))


# ---------- no leakage through the held-out samples ----------

@pytest.mark.parametrize("method,k", [("anova", 5), ("mi", 5), ("rf", 5), ("rfe", 5), ("corr", None)])
def test_selection_ignores_the_test_fold(data, config, method, k):
    X, y = data
    cfg = with_method(config, method, n_features=k)
    _, _, train_idx, test_idx = next(_cv_splits(X, y, cfg))
    a = _prepare_fold(X, y, train_idx, test_idx, cfg, fold_seed=0)
    y_tampered = y.copy()
    y_tampered.iloc[test_idx] = 1 - y_tampered.iloc[test_idx]            # flip every test label
    b = _prepare_fold(X, y_tampered, train_idx, test_idx, cfg, fold_seed=0)
    assert (selected_mask(a[-1], 30) == selected_mask(b[-1], 30)).all()   # same features selected
    assert np.allclose(a[0], b[0])                                        # same transformed training data


def test_selection_depends_on_the_training_labels(data, config):
    X, y = data
    cfg = with_method(config, "anova", n_features=3)
    _, _, train_idx, test_idx = next(_cv_splits(X, y, cfg))
    a = _prepare_fold(X, y, train_idx, test_idx, cfg, fold_seed=0)
    y_shuffled = y.copy()
    y_shuffled.iloc[train_idx] = np.random.default_rng(0).permutation(y.iloc[train_idx].to_numpy())
    b = _prepare_fold(X, y_shuffled, train_idx, test_idx, cfg, fold_seed=0)
    assert not (selected_mask(a[-1], 30) == selected_mask(b[-1], 30)).all()   # the selector does use training labels


# ---------- fold masks and cross-validation ----------

def test_fold_feature_masks_shape_counts_and_reproducibility(data, config):
    X, y = data
    cfg = with_method(config, "anova", n_features=5)
    m1, m2 = fold_feature_masks(X, y, cfg), fold_feature_masks(X, y, cfg)
    assert m1.shape == (3, 30) and (m1.sum(axis=1) == 5).all() and (m1 == m2).all()
    corr_masks = fold_feature_masks(X, y, with_method(config, "corr", corr_threshold=0.9))
    assert corr_masks.shape == (3, 30) and (corr_masks.sum(axis=1) < 30).all()


def test_network_input_size_follows_the_selection(data, config, monkeypatch):
    X, y = data
    seen = []

    def spy(input_dim, cfg):
        seen.append(input_dim)
        return build_ann(input_dim, cfg)

    df = cross_validate(spy, X, y, with_method(config, "anova", n_features=4))
    assert len(df) == 3 and set(seen) == {4}
    seen.clear()
    cross_validate(spy, X, y, with_method(config, "pca", n_features=6))
    assert set(seen) == {6}
