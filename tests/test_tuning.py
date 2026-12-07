"""Tests for src/tuning.py. Most use a cheap synthetic objective (no network training).

Run from the repo root:  python -m pytest
"""
import copy
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.tuning as tuning
from src.tuning import (
    TrialEvaluator, apply_params, best_of_first, matching_trials, choose_orthogonal_array, grid_search,
    optuna_search, orthogonal_array, random_search, search_space_size,
    signal_to_noise_larger_is_better, taguchi_search,
)
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]

SPACE = {"a": [1, 2, 3], "b": [10, 20, 30], "c": ["x", "y", "z"], "d": [0.1, 0.2, 0.3]}  # 81 configs


def synthetic(params):
    """Additive landscape: the best level of every factor is the LAST one."""
    s = 0.90 + 0.01 * SPACE["a"].index(params["a"]) + 0.03 * SPACE["b"].index(params["b"]) \
        + 0.005 * SPACE["c"].index(params["c"]) + 0.002 * SPACE["d"].index(params["d"])
    return {"score": s, "fold_scores": np.array([s - 0.001, s + 0.001]), "seconds": 1.0}


class CountingObjective:
    def __init__(self):
        self.calls = []

    def __call__(self, params):
        self.calls.append(tuple(sorted(params.items())))
        return synthetic(params)


# ---------- orthogonal arrays ----------

@pytest.mark.parametrize("name,levels", [("L9", [3] * 4), ("L18", [2] + [3] * 7)])
def test_orthogonal_arrays_are_balanced(name, levels):
    A = orthogonal_array(name)
    assert A.shape == (9 if name == "L9" else 18, len(levels))
    for col, n in zip(A.T, levels):
        assert sorted(set(col)) == list(range(n))                 # levels 0..n-1
        assert len(set(np.bincount(col))) == 1                     # each level equally often
    for i, j in itertools.combinations(range(A.shape[1]), 2):      # every pair of columns
        pairs = [tuple(r) for r in A[:, [i, j]]]
        assert len(set(pairs)) == levels[i] * levels[j]            # all level combinations
        assert len(set(pairs.count(p) for p in set(pairs))) == 1   # appear equally often


def test_choose_array():
    assert choose_orthogonal_array(SPACE)[0] == "L9"
    big = {f"f{i}": [1, 2, 3] for i in range(6)}
    big["two"] = [1, 2]
    name, cols = choose_orthogonal_array(big)
    assert name == "L18" and cols["two"] == 0
    with pytest.raises(ValueError):
        choose_orthogonal_array({"a": [1, 2, 3, 4]})
    with pytest.raises(ValueError):
        choose_orthogonal_array({f"f{i}": [1, 2, 3] for i in range(8)})


def test_signal_to_noise():
    assert signal_to_noise_larger_is_better([0.9, 0.9]) == pytest.approx(-10 * np.log10(1 / 0.81))
    assert signal_to_noise_larger_is_better([0.95] * 3) > signal_to_noise_larger_is_better([0.90] * 3)
    # same mean, more variability -> lower S/N (robustness is rewarded)
    assert signal_to_noise_larger_is_better([0.9, 0.9]) > signal_to_noise_larger_is_better([0.8, 1.0])


# ---------- applying parameters ----------

def test_apply_params_does_not_mutate_and_sets_fields():
    base = {"model": {"hidden_layers": [15], "activation": "sigmoid", "dropout": 0.0, "l2": 0.0},
            "training": {"learning_rate": 0.001, "max_epochs": 200, "batch_size": 32, "optimizer": "adam"}}
    snapshot = copy.deepcopy(base)
    cfg = apply_params(base, {"hidden_width": 8, "n_layers": 2, "activation": "relu",
                              "learning_rate": 0.01, "l2": 1e-4})
    assert base == snapshot
    assert cfg["model"]["hidden_layers"] == [8, 8] and cfg["model"]["activation"] == "relu"
    assert cfg["training"]["learning_rate"] == 0.01 and cfg["model"]["l2"] == 1e-4
    # width alone keeps the base number of layers
    assert apply_params(base, {"hidden_width": 30})["model"]["hidden_layers"] == [30]
    with pytest.raises(ValueError):
        apply_params(base, {"banana": 1})


# ---------- grid / random ----------

def test_grid_evaluates_every_config_once_and_finds_optimum():
    obj = CountingObjective()
    r = grid_search(SPACE, obj)
    assert len(obj.calls) == len(set(obj.calls)) == search_space_size(SPACE) == 81
    assert r["best_params"] == {"a": 3, "b": 30, "c": "z", "d": 0.3}
    assert r["n_trials"] == r["n_unique"] == 81 and r["total_seconds"] == 81.0


def test_random_search_distinct_reproducible_and_capped():
    r1 = random_search(SPACE, synthetic, n_trials=20, seed=1)
    r2 = random_search(SPACE, synthetic, n_trials=20, seed=1)
    r3 = random_search(SPACE, synthetic, n_trials=20, seed=2)
    assert r1["n_trials"] == r1["n_unique"] == 20                # distinct configurations
    assert r1["trials"].equals(r2["trials"])                      # same seed, same search
    assert not r1["trials"].drop(columns=["trial"]).equals(r3["trials"].drop(columns=["trial"]))
    assert random_search(SPACE, synthetic, n_trials=500, seed=0)["n_trials"] == 81   # capped
    # prefix of a long run == shorter run of the same seed
    short = random_search(SPACE, synthetic, n_trials=7, seed=1)
    assert short["trials"][list(SPACE)].equals(r1["trials"].head(7)[list(SPACE)])


def test_best_so_far_is_monotonic_and_best_of_first():
    r = random_search(SPACE, synthetic, n_trials=30, seed=3)
    assert r["trials"]["best_so_far"].is_monotonic_increasing
    params, score = best_of_first(r["trials"], 5, list(SPACE))
    assert score == r["trials"].head(5)["score"].max()
    assert score <= r["best_score"]


# ---------- Taguchi ----------

def test_taguchi_finds_optimum_of_additive_landscape_with_few_runs():
    r = taguchi_search(SPACE, synthetic)
    assert r["oa"] == "L9"
    assert r["n_trials"] == 10                                    # 9 orthogonal runs + 1 confirmation
    assert r["predicted_params"] == {"a": 3, "b": 30, "c": "z", "d": 0.3}
    assert r["best_params"] == r["predicted_params"]
    assert r["predicted_score"] == pytest.approx(max(synthetic(dict(zip(SPACE, c)))["score"]
                                                    for c in itertools.product(*SPACE.values())))
    assert list(r["trials"]["phase"]).count("oa") == 9 and r["trials"]["phase"].iloc[-1] == "confirmation"


def test_taguchi_main_effects_and_contributions():
    r = taguchi_search(SPACE, synthetic)
    me = r["main_effects"]
    assert len(me) == 12 and {"factor", "level", "mean_sn", "mean_score"} <= set(me.columns)
    assert r["contribution"].sum() == pytest.approx(100.0, abs=1e-6)   # saturated L9: no error term
    assert r["contribution"].idxmax() == "b"                      # b has the biggest effect (0.03 per level)
    assert r["contribution"].idxmin() == "d"


def test_taguchi_l18_with_mixed_levels():
    space = {"two": [0, 1], **{f"f{i}": [1, 2, 3] for i in range(5)}}
    def f(p):
        s = 0.9 + 0.01 * p["two"] + 0.01 * p["f0"]
        return {"score": s, "fold_scores": np.array([s - 0.001, s + 0.001]), "seconds": 0.5}
    r = taguchi_search(space, f)
    assert r["oa"] == "L18" and r["n_trials"] == 19
    assert r["predicted_params"]["two"] == 1 and r["predicted_params"]["f0"] == 3


# ---------- Optuna ----------

def test_optuna_search_budget_reproducibility_and_prefix():
    pytest.importorskip("optuna")
    a = optuna_search(SPACE, synthetic, n_trials=12, seed=4)
    b = optuna_search(SPACE, synthetic, n_trials=12, seed=4)
    assert a["n_trials"] == 12 and a["trials"][list(SPACE)].equals(b["trials"][list(SPACE)])
    short = optuna_search(SPACE, synthetic, n_trials=6, seed=4)
    assert short["trials"][list(SPACE)].equals(a["trials"].head(6)[list(SPACE)])


def test_optuna_beats_worst_case_on_easy_landscape():
    pytest.importorskip("optuna")
    r = optuna_search(SPACE, synthetic, n_trials=25, seed=0)
    all_scores = sorted(synthetic(dict(zip(SPACE, c)))["score"] for c in itertools.product(*SPACE.values()))
    assert r["best_score"] >= all_scores[int(0.8 * len(all_scores))]   # top 20 % of the space


# ---------- evaluator ----------

def test_evaluator_caches_and_reports_original_time(monkeypatch):
    calls = []

    def fake_cv(builder, X, y, cfg, n_jobs=None, threshold=0.5):
        calls.append((cfg["evaluation"]["cv_folds"], cfg["evaluation"]["cv_repeats"], cfg["model"]["hidden_layers"]))
        return pd.DataFrame({m: [0.9, 0.95] for m in ["accuracy", "precision", "recall", "f1", "roc_auc", "fn", "fp"]})

    monkeypatch.setattr(tuning, "cross_validate", fake_cv)
    base = {"model": {"hidden_layers": [15], "activation": "sigmoid", "dropout": 0.0, "l2": 0.0},
            "training": {"learning_rate": 0.001, "max_epochs": 200, "batch_size": 32, "optimizer": "adam"},
            "evaluation": {"cv_folds": 10, "cv_repeats": 5}}
    ev = TrialEvaluator(None, None, base, metric="accuracy", cv_folds=5, cv_repeats=2)
    r1, r2 = ev({"hidden_width": 8}), ev({"hidden_width": 8})
    assert r1 is r2 and len(calls) == 1 and ev.n_computed == 1
    assert calls[0] == (5, 2, [8])                       # tuning CV overrides the base 10 x 5
    assert base["evaluation"]["cv_folds"] == 10          # base config untouched
    assert r1["score"] == pytest.approx(0.925) and r1["seconds"] >= 0


def test_evaluator_with_real_training_smoke():
    cfg = copy.deepcopy(load_config(str(ROOT / "config.yaml")))
    cfg["data"]["source"] = "sklearn"
    cfg["evaluation"].update(n_jobs=1)
    cfg["training"].update(max_epochs=5, early_stopping_patience=2)
    from src.data import load_raw_data
    X, y = load_raw_data(cfg)
    ev = TrialEvaluator(X, y, cfg, cv_folds=3, cv_repeats=1)
    r = grid_search({"hidden_width": [4, 6], "activation": ["sigmoid", "relu"]}, ev)
    assert r["n_trials"] == 4 and 0.0 < r["best_score"] <= 1.0
    assert len(ev.cache) == 4 and (r["trials"]["seconds"] > 0).all()


def test_matching_trials_handles_int_float_and_string_mixes():
    trials = pd.DataFrame({"n_estimators": [50, 100, 100], "learning_rate": [0.1, 0.1, 0.3],
                           "max_features": ["sqrt", "sqrt", 0.5], "score": [0.9, 0.95, 0.96]})
    # pandas turns a mixed int/float dict into floats; the lookup must still find the row
    default = {"n_estimators": 100.0, "learning_rate": 0.1, "max_features": "sqrt"}
    assert list(matching_trials(trials, default)) == [False, True, False]
    assert list(matching_trials(trials, {"n_estimators": 100, "max_features": 0.5})) == [False, False, True]
    assert not matching_trials(trials, {"n_estimators": 7}).any()
