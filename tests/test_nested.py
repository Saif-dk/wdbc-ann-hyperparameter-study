"""Tests for src/nested.py: nested cross-validation and the pre-declared selection rule.

Run from the repo root:  python -m pytest
"""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import load_raw_data
from src.models import build_ann
from src.nested import (
    _nested_outer_fold, ann_search_configs, apply_selection_rule, build_candidate_specs,
    nested_cross_validate, outer_fold_metrics,
)
from src.train import _cv_splits, cross_validate_proba
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def config():
    cfg = copy.deepcopy(load_config(str(ROOT / "config.yaml")))
    cfg["data"]["source"] = "sklearn"
    cfg["seed"] = 9
    cfg["evaluation"].update(cv_folds=3, cv_repeats=1, inner_val_fraction=0.2, n_jobs=1)
    cfg["model"].update(hidden_layers=[15], activation="sigmoid", dropout=0.0, l2=0.0)
    cfg["training"].update(optimizer="adam", learning_rate=0.001, batch_size=32, max_epochs=6, early_stopping_patience=2, pos_weight=None)
    cfg["baselines"]["models"]["logreg"]["search_space"] = {"C": [0.01, 1.0]}
    cfg["baselines"]["models"]["svm"]["search_space"] = {"C": [1.0, 3.0], "gamma": ["scale", 0.01]}
    cfg["nested"].update(inner_folds=2, ann_inner_folds=2, ann_search_budget=3)
    return cfg


@pytest.fixture(scope="module")
def data(config):
    return load_raw_data(config)


# ---------- candidates ----------

def test_candidate_specs(config):
    specs = build_candidate_specs(config)
    assert set(specs) == {"logreg", "svm", "ann_paper", "ann_tuned"}
    assert len(specs["logreg"]["configs"]) == 2 and len(specs["svm"]["configs"]) == 4
    assert specs["ann_paper"]["configs"] == [{}]                         # nothing to tune
    tuned = ann_search_configs(config)
    assert len(tuned) == 3 and len({tuple(sorted(c.items())) for c in tuned}) == 3          # distinct
    baseline = {"hidden_width": 15, "learning_rate": 0.001, "activation": "sigmoid", "max_epochs": config["training"]["max_epochs"]}
    assert tuned[0] == baseline                                          # the tuned ANN can always fall back to the paper config
    real = load_config(str(ROOT / "config.yaml"))                        # and in the real config that config is a point of the Step 7 space
    space = real["tuning"]["experiment_a"]["search_space"]
    first = ann_search_configs(real)[0]
    assert all(first[k] in space[k] for k in space)
    assert ann_search_configs(config) == tuned                           # deterministic
    bad = copy.deepcopy(config)
    bad["nested"]["candidates"] = ["banana"]
    with pytest.raises(ValueError):
        build_candidate_specs(bad)


# ---------- nested CV ----------

@pytest.fixture(scope="module")
def run(config, data):
    X, y = data
    return nested_cross_validate(config, X, y)


def test_output_structure(run, config, data):
    X, _ = data
    preds, chosen = run["preds"], run["chosen"]
    assert set(preds["candidate"]) == {"logreg", "svm", "ann_paper", "ann_tuned"}
    for cand, sub in preds.groupby("candidate"):
        assert sorted(sub["row"]) == list(range(len(X)))                 # every patient tested once per repeat
    assert preds["proba"].between(0, 1).all() and len(chosen) == 3 * 4
    grids = build_candidate_specs(config)
    import json
    for _, r in chosen.iterrows():
        assert json.loads(r["params"]) in grids[r["candidate"]]["configs"]      # chosen parameters come from the candidate's grid


def test_ann_paper_equals_the_plain_cross_validation(run, config, data):
    """The untuned ANN in the nested loop must reproduce the earlier (non-nested) evaluation exactly."""
    X, y = data
    plain = cross_validate_proba(build_ann, X, y, config)
    plain = plain[plain.split == "test"].sort_values(["repeat", "fold", "row"]).reset_index(drop=True)
    nested = run["preds"].query("candidate == 'ann_paper'").sort_values(["repeat", "fold", "row"]).reset_index(drop=True)
    assert np.allclose(plain["proba"], nested["proba"], atol=1e-6)


def test_nothing_from_the_outer_test_fold_reaches_tuning_or_training(config, data):
    """Flip the labels of one outer test fold (fixed indices): chosen hyperparameters and predictions must not change."""
    X, y = data
    specs = build_candidate_specs(config)
    _, _, train_idx, test_idx = next(_cv_splits(X, y, config))
    y_bad = y.copy()
    y_bad.iloc[test_idx] = 1 - y_bad.iloc[test_idx]
    a = _nested_outer_fold(specs, X, y, train_idx, test_idx, config, 0, 0, 11)
    b = _nested_outer_fold(specs, X, y_bad, train_idx, test_idx, config, 0, 0, 11)
    for cand in specs:
        assert a["results"][cand]["params"] == b["results"][cand]["params"]
        assert np.allclose(a["results"][cand]["proba"], b["results"][cand]["proba"])


def test_nested_is_reproducible(run, config, data):
    X, y = data
    again = nested_cross_validate(config, X, y)
    assert run["preds"].equals(again["preds"])
    assert run["chosen"].drop(columns="seconds").equals(again["chosen"].drop(columns="seconds"))


def test_outer_fold_metrics(run):
    m = outer_fold_metrics(run["preds"])
    assert len(m) == 3 * 4 and {"accuracy", "recall", "fn", "brier", "log_loss", "candidate"} <= set(m.columns)
    assert m["accuracy"].between(0, 1).all()


# ---------- the selection rule ----------

def folds(spec: dict, n=30, seed=0) -> pd.DataFrame:
    """Synthetic per-fold results. spec: candidate -> (accuracy, recall, brier, fn)."""
    rng = np.random.default_rng(seed)
    rows = []
    for cand, (acc, rec, brier, fn) in spec.items():
        for i in range(n):
            rows.append({"candidate": cand, "repeat": i // 10, "fold": i % 10,
                         "accuracy": acc + 0.002 * rng.standard_normal(), "recall": rec + 0.002 * rng.standard_normal(),
                         "brier": brier + 1e-4 * rng.standard_normal(), "fn": fn + 0.01 * rng.standard_normal()})
    return pd.DataFrame(rows)


@pytest.fixture()
def rule_cfg(config):
    cfg = copy.deepcopy(config)
    cfg["nested"]["selection"]["recall_guard"] = True
    return cfg


def test_rule_picks_the_simplest_of_the_tied_candidates(rule_cfg):
    pf = folds({"logreg": (0.975, 0.96, 0.020, 0.8), "svm": (0.9755, 0.96, 0.018, 0.8),
                "ann_paper": (0.9752, 0.96, 0.019, 0.8), "ann_tuned": (0.9751, 0.96, 0.019, 0.8)})
    out = apply_selection_rule(pf, rule_cfg)
    assert out["table"]["tied on accuracy"].all() and out["chosen"] == "logreg"      # tier 1 wins although its Brier is worst


def test_rule_excludes_clearly_worse_candidates(rule_cfg):
    pf = folds({"logreg": (0.940, 0.95, 0.020, 0.8), "svm": (0.976, 0.96, 0.018, 0.8),
                "ann_paper": (0.9755, 0.96, 0.019, 0.8), "ann_tuned": (0.9752, 0.96, 0.019, 0.8)})
    out = apply_selection_rule(pf, rule_cfg)
    assert not out["table"].loc["logreg", "tied on accuracy"] and out["chosen"] == "svm"


def test_recall_guard_blocks_a_simple_model_that_misses_more_cancers(rule_cfg):
    spec = {"logreg": (0.9755, 0.930, 0.020, 1.5), "svm": (0.9755, 0.965, 0.018, 0.7),
            "ann_paper": (0.9752, 0.960, 0.019, 0.8), "ann_tuned": (0.9751, 0.960, 0.019, 0.8)}
    out = apply_selection_rule(folds(spec), rule_cfg)
    assert not out["table"].loc["logreg", "passes recall guard"] and out["chosen"] == "svm"
    off = copy.deepcopy(rule_cfg)
    off["nested"]["selection"]["recall_guard"] = False
    assert apply_selection_rule(folds(spec), off)["chosen"] == "logreg"             # without the guard the simple model would win


def test_rule_breaks_tier_ties_by_brier_then_missed_cancers(rule_cfg):
    spec = {"logreg": (0.930, 0.90, 0.030, 2.0), "svm": (0.930, 0.90, 0.030, 2.0),
            "ann_paper": (0.9760, 0.96, 0.021, 0.8), "ann_tuned": (0.9760, 0.96, 0.017, 0.9)}
    out = apply_selection_rule(folds(spec), rule_cfg)
    assert out["chosen"] == "ann_tuned"                                              # same tier 3: lower Brier wins
    spec["ann_tuned"] = (0.9760, 0.96, 0.021, 0.5)
    spec["ann_paper"] = (0.9760, 0.96, 0.021, 0.9)
    pf = folds(spec)
    pf.loc[pf.candidate == "ann_tuned", "brier"] = pf.loc[pf.candidate == "ann_paper", "brier"].to_numpy()   # identical Brier
    assert apply_selection_rule(pf, rule_cfg)["chosen"] == "ann_tuned"             # then fewer missed cancers


def test_rule_reports_its_steps(rule_cfg):
    pf = folds({"logreg": (0.975, 0.96, 0.02, 0.8), "svm": (0.976, 0.96, 0.018, 0.8),
                "ann_paper": (0.9755, 0.96, 0.019, 0.8), "ann_tuned": (0.9752, 0.96, 0.019, 0.8)})
    out = apply_selection_rule(pf, rule_cfg)
    assert len(out["steps"]) == 6 and "select: " + out["chosen"] in out["steps"][-1]
