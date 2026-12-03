"""Tests for the cross-validation machinery (src/train.py::cross_validate).

Run from the repo root:  python -m pytest
"""
import copy
from pathlib import Path

import numpy as np
import pytest

from src.data import load_raw_data
from src.models import build_ann
from src.train import _cv_splits, _prepare_fold, cross_validate
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config():
    cfg = copy.deepcopy(load_config(str(ROOT / "config.yaml")))
    cfg["data"]["source"] = "sklearn"
    cfg["seed"] = 3
    cfg["evaluation"].update(cv_folds=3, cv_repeats=2, inner_val_fraction=0.15, n_jobs=1)  # tests must not depend on the user's n_jobs
    cfg["model"].update(hidden_layers=[8], activation="sigmoid", dropout=0.0, l2=0.0)
    cfg["training"].update(optimizer="adam", learning_rate=0.01, batch_size=32,
                           max_epochs=8, early_stopping_patience=3)
    return cfg


@pytest.fixture(scope="module")
def data(config):
    return load_raw_data(config)


def test_splits_count_and_no_overlap(data, config):
    X, y = data
    splits = list(_cv_splits(X, y, config))
    assert len(splits) == 3 * 2
    for _, _, train_idx, test_idx in splits:
        assert not set(train_idx) & set(test_idx)          # nothing in both train and test
        assert len(train_idx) + len(test_idx) == len(X)


def test_each_sample_is_tested_once_per_repeat(data, config):
    X, y = data
    for repeat in range(2):
        tested = np.concatenate([te for r, _, _, te in _cv_splits(X, y, config) if r == repeat])
        assert sorted(tested) == list(range(len(X)))


def test_folds_are_stratified(data, config):
    X, y = data
    for _, _, _, test_idx in _cv_splits(X, y, config):
        assert abs(y.values[test_idx].mean() - y.mean()) < 0.03


def test_fold_preparation_has_no_leakage(data, config):
    X, y = data
    _, _, train_idx, test_idx = next(_cv_splits(X, y, config))
    A_tr, y_tr, A_va, y_va, A_te, y_te, pre = _prepare_fold(X, y, train_idx, test_idx, config, fold_seed=0)

    assert len(A_tr) + len(A_va) == len(train_idx) and len(A_te) == len(test_idx)
    scaler = pre.named_steps["scaler"]
    # scaler fitted on inner-train only: it is centred there, and NOT centred on val/test
    assert np.allclose(A_tr.mean(axis=0), 0, atol=1e-4)
    assert not np.allclose(A_te.mean(axis=0), 0, atol=1e-4)
    assert not np.allclose(scaler.mean_, np.asarray(X).mean(axis=0))   # not the global mean


def test_output_format(data, config):
    X, y = data
    df = cross_validate(build_ann, X, y, config)
    assert len(df) == 6
    assert {"accuracy", "recall", "f1", "roc_auc", "fn", "repeat", "fold"} <= set(df.columns)
    assert df["accuracy"].between(0, 1).all()


def test_cross_validation_is_reproducible(data, config):
    X, y = data
    a = cross_validate(build_ann, X, y, config)
    b = cross_validate(build_ann, X, y, config)
    assert a.equals(b)


def test_parallel_matches_serial(data, config):
    X, y = data
    serial = cross_validate(build_ann, X, y, config, n_jobs=1)
    parallel = cross_validate(build_ann, X, y, config, n_jobs=2)
    assert np.allclose(serial.drop(columns=[]).values.astype(float), parallel.values.astype(float), equal_nan=True)
