"""Tests for src/threshold.py and train.cross_validate_proba.

Run from the repo root:  python -m pytest
"""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import load_raw_data
from src.models import build_ann
from src.threshold import (
    CANDIDATES, evaluate_policy, evaluate_thresholds, expected_cost, fbeta, select_threshold,
)
from src.train import cross_validate, cross_validate_proba
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


# ---------- fbeta ----------

def test_fbeta_values():
    assert fbeta(tp=2, fp=1, fn=1, beta=1) == pytest.approx(2 / 3)          # F1 = 2/3 for the 2/1/1 example
    # F2 = 5*tp / (5*tp + 4*fn + fp) = 10 / (10 + 4 + 1)
    assert fbeta(tp=2, fp=1, fn=1, beta=2) == pytest.approx(10 / 15)
    assert fbeta(0, 0, 0) == 0.0
    # beta = 2 punishes a missed cancer more than a false alarm
    assert fbeta(tp=8, fp=2, fn=0, beta=2) > fbeta(tp=8, fp=0, fn=2, beta=2)


# ---------- threshold selection ----------

Y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
P = np.array([0.9, 0.8, 0.6, 0.15, 0.35, 0.3, 0.2, 0.1, 0.05, 0.02])   # one hard malignant case at 0.15


def test_fbeta_policy_prefers_low_threshold_when_a_cancer_is_hard():
    thr = select_threshold(Y, P, policy="fbeta", beta=2.0)
    assert thr <= 0.15                                       # must catch the case scored 0.15
    assert (P >= thr)[:4].all()                              # all malignant cases are flagged


def test_fbeta_policy_ties_break_toward_half():
    y, p = np.array([1, 1, 0, 0]), np.array([0.9, 0.8, 0.1, 0.05])      # many thresholds are perfect
    assert select_threshold(y, p, policy="fbeta") == pytest.approx(0.5, abs=0.03)


def test_recall_target_policy():
    thr = select_threshold(Y, P, policy="recall_target", target_recall=1.0)
    assert thr <= 0.15 and thr == max(c for c in CANDIDATES if (P >= c)[:4].all())   # largest threshold that keeps recall 1
    half = select_threshold(Y, P, policy="recall_target", target_recall=0.75)
    assert half > thr                                        # a looser target allows a higher threshold


def test_select_threshold_edge_cases():
    assert select_threshold([0, 0, 0], [0.1, 0.2, 0.3]) == 0.5       # no positives: undefined
    assert select_threshold([1, 1], [0.6, 0.7]) == 0.5               # no negatives: undefined
    with pytest.raises(ValueError):
        select_threshold(Y, P, policy="banana")


def test_expected_cost():
    df = pd.DataFrame({"fn": [1, 0, 2], "fp": [3, 4, 0]})
    assert list(expected_cost(df, fn_cost=10)) == [13, 4, 20]
    assert list(expected_cost(df, fn_cost=1)) == [4, 4, 2]


# ---------- cross_validate_proba and evaluation ----------

@pytest.fixture(scope="module")
def setup():
    cfg = copy.deepcopy(load_config(str(ROOT / "config.yaml")))
    cfg["data"]["source"] = "sklearn"
    cfg["seed"] = 5
    cfg["evaluation"].update(cv_folds=3, cv_repeats=2, inner_val_fraction=0.2, n_jobs=1)
    cfg["model"].update(hidden_layers=[8], activation="sigmoid", dropout=0.0, l2=0.0)
    cfg["training"].update(optimizer="adam", learning_rate=0.01, batch_size=32, max_epochs=10,
                           early_stopping_patience=3, pos_weight=None)
    X, y = load_raw_data(cfg)
    return cfg, X, y, cross_validate_proba(build_ann, X, y, cfg)


def test_proba_table_structure(setup):
    cfg, X, y, preds = setup
    assert set(preds["split"]) == {"test", "val"} and preds["proba"].between(0, 1).all()
    assert preds.groupby(["repeat", "fold"]).ngroups == 6
    test = preds[preds["split"] == "test"]
    for rep in range(2):                                     # every sample tested once per repeat
        rows = test[test["repeat"] == rep]["row"].tolist()
        assert sorted(rows) == list(range(len(X)))
    assert (test["y_true"].to_numpy() == y.to_numpy()[test["row"].to_numpy()]).all()   # labels aligned


def test_threshold_half_matches_cross_validate(setup):
    cfg, X, y, preds = setup
    ref = cross_validate(build_ann, X, y, cfg)
    got = evaluate_thresholds(preds, [0.5])
    assert np.allclose(got["accuracy"], ref["accuracy"]) and (got["fn"].to_numpy() == ref["fn"].to_numpy()).all()


def test_lower_threshold_never_misses_more(setup):
    _, _, _, preds = setup
    ev = evaluate_thresholds(preds, [0.9, 0.5, 0.3, 0.1])
    means = ev.groupby("threshold")[["fn", "fp", "recall"]].mean().sort_index(ascending=False)
    assert means["fn"].is_monotonic_decreasing and means["fp"].is_monotonic_increasing
    assert means["recall"].is_monotonic_increasing
    assert ev["roc_auc"].groupby([ev["repeat"], ev["fold"]]).nunique().max() == 1    # AUC is threshold-free


def test_policy_threshold_is_chosen_without_looking_at_test_rows(setup):
    _, _, _, preds = setup
    original = evaluate_policy(preds, "fbeta")["threshold"].to_numpy()
    tampered = preds.copy()
    test_mask = tampered["split"] == "test"
    tampered.loc[test_mask, "y_true"] = 1 - tampered.loc[test_mask, "y_true"]   # destroy the test labels
    assert (evaluate_policy(tampered, "fbeta")["threshold"].to_numpy() == original).all()
    # ... but the reported metrics do depend on the test rows, as they should
    assert not np.allclose(evaluate_policy(tampered, "fbeta")["accuracy"], evaluate_policy(preds, "fbeta")["accuracy"])
