"""Tests guarding against data leakage and split mistakes.

Run from the repo root:  python -m pytest
"""
import copy
from pathlib import Path

import numpy as np
import pytest

from src.data import build_preprocessor, load_raw_data, split_data
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config():
    cfg = load_config(str(ROOT / "config.yaml"))
    cfg = copy.deepcopy(cfg)
    cfg["data"]["source"] = "sklearn"  # tests must not depend on a local data file
    return cfg


@pytest.fixture(scope="module")
def data(config):
    X, y = load_raw_data(config)
    return X, y, split_data(X, y, config)


def test_labels_malignant_is_positive(data):
    _, y, _ = data
    # WDBC has 212 malignant and 357 benign; malignant must be the positive class
    assert int(y.sum()) == 212


def test_split_sizes(data, config):
    X, _, (X_tr, X_va, X_te, *_) = data
    n = len(X)
    assert len(X_tr) + len(X_va) + len(X_te) == n
    assert abs(len(X_te) - config["data"]["test_size"] * n) <= 1
    assert abs(len(X_va) - config["data"]["val_size"] * n) <= 1


def test_splits_are_disjoint_and_complete(data):
    X, _, (X_tr, X_va, X_te, *_) = data
    tr, va, te = set(X_tr.index), set(X_va.index), set(X_te.index)
    assert not (tr & va) and not (tr & te) and not (va & te)   # no sample in two sets
    assert tr | va | te == set(X.index)                        # nothing lost


def test_features_and_labels_stay_aligned(data):
    _, y, (X_tr, X_va, X_te, y_tr, y_va, y_te) = data
    for Xs, ys in [(X_tr, y_tr), (X_va, y_va), (X_te, y_te)]:
        assert list(Xs.index) == list(ys.index)
        assert (y.loc[ys.index] == ys).all()


def test_stratification_preserves_class_ratio(data):
    _, y, (_, _, _, y_tr, y_va, y_te) = data
    overall = y.mean()
    for ys in (y_tr, y_va, y_te):
        assert abs(ys.mean() - overall) < 0.02


def test_split_is_reproducible_and_seed_dependent(data, config):
    X, y, (X_tr, *_) = data
    same = split_data(X, y, config)[0]
    assert list(same.index) == list(X_tr.index)

    other_cfg = copy.deepcopy(config)
    other_cfg["seed"] = config["seed"] + 1
    other = split_data(X, y, other_cfg)[0]
    assert list(other.index) != list(X_tr.index)


def test_invalid_sizes_raise(data, config):
    X, y, _ = data
    bad = copy.deepcopy(config)
    bad["data"]["test_size"], bad["data"]["val_size"] = 0.6, 0.5
    with pytest.raises(ValueError):
        split_data(X, y, bad)


def test_scaler_learns_from_training_data_only(data, config):
    X, _, (X_tr, _, X_te, *_) = data
    pre = build_preprocessor(config).fit(X_tr)
    scaler = pre.named_steps["scaler"]

    # statistics equal the TRAIN statistics ...
    assert np.allclose(scaler.mean_, X_tr.mean().values)
    # ... and differ from the full-dataset statistics (otherwise it would be a leak)
    assert not np.allclose(scaler.mean_, X.mean().values)

    # train is centred by construction; test is NOT exactly centred
    assert np.allclose(pre.transform(X_tr).mean(axis=0), 0, atol=1e-8)
    assert not np.allclose(pre.transform(X_te).mean(axis=0), 0, atol=1e-8)


def test_preprocessor_is_unfitted_and_optional_pca(config):
    pre = build_preprocessor(config)
    assert not hasattr(pre.named_steps["scaler"], "mean_")  # returned unfitted

    cfg = copy.deepcopy(config)
    cfg["preprocessing"] = {"pca_components": 10}
    assert "pca" in build_preprocessor(cfg).named_steps
