"""Tests for src/explain.py and train.explain_cross_validate.

Run from the repo root:  python -m pytest
"""
import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from src.data import load_raw_data
from src.explain import (
    ablation_curve, feature_groups, integrated_gradients, model_logit, permutation_importance, shap_values,
)
from src.models import build_ann
from src.train import explain_cross_validate
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]


# ---------- integrated gradients ----------

def small_net(d=6, seed=0):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(d, 8), nn.Sigmoid(), nn.Linear(8, 1))


def test_ig_completeness():
    """Attributions of a sample sum to logit(sample) - logit(baseline)."""
    net, rng = small_net(), np.random.default_rng(0)
    X = rng.normal(size=(20, 6)).astype(np.float32)
    ig = integrated_gradients(net, X, steps=300)
    expected = model_logit(net, X) - model_logit(net, np.zeros((1, 6)))[0]
    assert ig.shape == (20, 6)
    assert np.allclose(ig.sum(axis=1), expected, atol=1e-3)


def test_ig_is_zero_for_ignored_features_and_for_the_baseline():
    net = nn.Sequential(nn.Linear(4, 1))
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[2.0, -1.0, 0.0, 0.0]]))
        net[0].bias.fill_(0.3)
    X = np.array([[1.0, 2.0, 5.0, -3.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    ig = integrated_gradients(net, X, steps=20)
    assert np.allclose(ig[0], [2.0, -2.0, 0.0, 0.0], atol=1e-5)          # linear model: weight x value
    assert np.allclose(ig[1], 0.0)                                         # the baseline explains nothing
    custom = integrated_gradients(net, X[:1], baseline=np.array([1.0, 2.0, 5.0, -3.0]), steps=20)
    assert np.allclose(custom, 0.0, atol=1e-6)                             # sample equal to its own baseline


# ---------- permutation importance ----------

def synthetic():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(600, 5)).astype(np.float32)
    X[:, 1] = X[:, 0]                                       # column 1 is an exact copy of column 0
    y = (X[:, 0] + 0.3 * rng.normal(size=600) > 0).astype(int)
    # the model uses the average of the two copies: either one alone can be shuffled without losing the signal
    predict = lambda A: 1 / (1 + np.exp(-4 * 0.5 * (A[:, 0] + A[:, 1])))
    return X, y, predict


def test_permutation_importance_finds_the_informative_columns():
    X, y, predict = synthetic()
    imp = permutation_importance(predict, X, y, feature_groups_by_index(5), n_repeats=5, seed=0).set_index("group")
    assert imp.loc["f2":"f4", "delta_log_loss"].abs().max() < 1e-9           # the model ignores columns 2-4
    assert imp.loc["f0", "delta_log_loss"] > 0.05 and imp.loc["f1", "delta_log_loss"] > 0.05


def feature_groups_by_index(d):
    return {f"f{i}": [i] for i in range(d)}


def test_group_permutation_exposes_what_single_permutation_underestimates():
    X, y, predict = synthetic()
    single = permutation_importance(predict, X, y, {"f0": [0]}, n_repeats=8, seed=0).iloc[0]["delta_log_loss"]
    joint = permutation_importance(predict, X, y, {"pair": [0, 1]}, n_repeats=8, seed=0).iloc[0]["delta_log_loss"]
    assert joint > 1.5 * single                              # shuffling both copies together hurts much more


def test_permutation_importance_is_reproducible_and_seed_dependent():
    X, y, predict = synthetic()
    g = feature_groups_by_index(5)
    a = permutation_importance(predict, X, y, g, 3, seed=3)
    b = permutation_importance(predict, X, y, g, 3, seed=3)
    c = permutation_importance(predict, X, y, g, 3, seed=4)
    assert a.equals(b) and not a["delta_log_loss"].equals(c["delta_log_loss"])


# ---------- ablation ----------

def test_ablation_top_features_hurt_more_than_random():
    X, y, predict = synthetic()
    curve = ablation_curve(predict, X, y, ranking=[0, 1, 2, 3, 4], ks=[1, 2], n_random=30, seed=0)
    base = curve[curve.k == 0]
    assert base.auc.nunique() == 1 and base.accuracy.nunique() == 1               # k = 0: nothing changed
    top2 = curve[(curve.kind == "top") & (curve.k == 2)].iloc[0]
    rnd2 = curve[(curve.kind == "random") & (curve.k == 2)].iloc[0]
    assert top2.accuracy < rnd2.accuracy and top2.log_loss > rnd2.log_loss
    # ranking the useless columns first: ablating them changes nothing
    useless = ablation_curve(predict, X, y, ranking=[2, 3, 4, 0, 1], ks=[1, 2], n_random=5, seed=0)
    assert useless[(useless.kind == "top") & (useless.k == 2)].iloc[0].accuracy == base.accuracy.iloc[0]


# ---------- feature groups ----------

def test_feature_groups_cover_every_feature_once():
    names = list(load_raw_data({"data": {"source": "sklearn", "drop_columns": []}})[0].columns)
    for by, n_groups, size in [("feature", 30, 1), ("characteristic", 10, 3), ("statistic", 3, 10)]:
        g = feature_groups(names, by)
        assert len(g) == n_groups and all(len(v) == size for v in g.values())
        assert sorted(i for v in g.values() for i in v) == list(range(30))
    assert set(feature_groups(names, "statistic")) == {"mean", "error", "worst"}
    with pytest.raises(ValueError):
        feature_groups(["banana"], "characteristic")
    with pytest.raises(ValueError):
        feature_groups(names, "banana")


# ---------- explanations inside cross-validation ----------

@pytest.fixture(scope="module")
def run():
    cfg = copy.deepcopy(load_config(str(ROOT / "config.yaml")))
    cfg["data"]["source"] = "sklearn"
    cfg["seed"] = 6
    cfg["evaluation"].update(cv_folds=3, cv_repeats=2, inner_val_fraction=0.2, n_jobs=1)
    cfg["model"].update(hidden_layers=[6], activation="sigmoid", dropout=0.0, l2=0.0)
    cfg["training"].update(optimizer="adam", learning_rate=0.01, batch_size=32, max_epochs=8, early_stopping_patience=3, pos_weight=None)
    X, y = load_raw_data(cfg)
    out = explain_cross_validate(build_ann, X, y, cfg, n_repeats=2, ig_steps=40, ks=(1, 3), n_random=3)
    return cfg, X, y, out


def test_output_structure(run):
    cfg, X, y, out = run
    n, folds = len(X), 6
    assert set(out) == {"perm", "ablation", "ig", "z", "lr_coef", "rank"}
    assert len(out["ig"]) == n * 2 and len(out["z"]) == n * 2                  # every patient tested once per repeat
    assert len(out["perm"]) == folds * (30 + 10 + 3)                           # features + characteristics + statistics
    assert len(out["lr_coef"]) == folds and len(out["rank"]) == folds
    assert set(out["perm"]["kind"]) == {"feature", "characteristic", "statistic"}
    assert len(out["ablation"]) == folds * 2 * 3                              # k in {0, 1, 3} x {top, random}


def test_ig_in_the_pipeline_satisfies_completeness(run):
    _, X, _, out = run
    ig = out["ig"]
    total = ig[list(X.columns)].sum(axis=1)
    assert np.allclose(total, ig["logit"] - ig["logit0"], atol=0.05)           # IG sums to logit - logit(average patient)
    assert np.allclose(1 / (1 + np.exp(-ig["logit"])), ig["proba"], atol=1e-5)


def test_ablation_ranking_and_ig_ignore_the_test_labels_of_their_fold(run):
    """Flip the test labels of one fold (fixed train / test indices): its ablation ranking and integrated
    gradients must not change, while its test-set importances do."""
    from src.explain import feature_groups
    from src.train import _cv_splits, _run_fold_explain
    cfg, X, y, _ = run
    names = list(X.columns)
    groups = {by: feature_groups(names, by) for by in ("feature", "characteristic", "statistic")}
    _, _, train_idx, test_idx = next(_cv_splits(X, y, cfg))
    y_bad = y.copy()
    y_bad.iloc[test_idx] = 1 - y_bad.iloc[test_idx]

    def go(labels):
        return _run_fold_explain(build_ann, X, labels, train_idx, test_idx, cfg, 0, 0, 11, names, groups, 3, 40, (1, 3), 3, 1.0)

    a, b = go(y), go(y_bad)
    assert (a["rank"] == b["rank"]).all()                                          # ranking from validation rows only
    assert np.allclose(a["ig"], b["ig"]) and np.allclose(a["logit"], b["logit"])   # IG uses no labels
    fa = a["perm"].query("kind == 'feature'")["delta_log_loss"].to_numpy()
    fb = b["perm"].query("kind == 'feature'")["delta_log_loss"].to_numpy()
    assert not np.allclose(fa, fb)                                                  # test importance does use the test labels


def test_explanations_are_reproducible(run):
    cfg, X, y, out = run
    again = explain_cross_validate(build_ann, X, y, cfg, n_repeats=2, ig_steps=40, ks=(1, 3), n_random=3)
    assert out["ig"].equals(again["ig"]) and out["perm"].equals(again["perm"]) and out["rank"].equals(again["rank"])


# ---------- SHAP ----------

def test_shap_efficiency_on_a_nonlinear_network():
    pytest.importorskip("shap")
    net, rng = small_net(), np.random.default_rng(2)
    X, bg = rng.normal(size=(15, 6)), rng.normal(size=(40, 6))
    fn = lambda A: model_logit(net, A)
    values, base = shap_values(fn, X, bg, n_permutations=10, seed=0)
    assert values.shape == (15, 6)
    assert np.allclose(values.sum(axis=1) + base, fn(X), atol=1e-4)           # SHAP values add up to the prediction
    assert base == pytest.approx(float(np.mean(fn(bg))), abs=1e-4)           # base = mean prediction over the background


def test_shap_is_exact_for_a_linear_model_and_zero_for_ignored_features():
    pytest.importorskip("shap")
    w = np.array([2.0, -1.0, 0.0, 0.5])
    fn = lambda A: np.asarray(A, dtype=float) @ w + 0.3
    rng = np.random.default_rng(3)
    X, bg = rng.normal(size=(10, 4)), rng.normal(size=(30, 4))
    values, _ = shap_values(fn, X, bg, n_permutations=5, seed=0)
    assert np.allclose(values, w * (X - bg.mean(axis=0)), atol=1e-8)          # exact: weight x (value - background mean)
    assert np.allclose(values[:, 2], 0.0)


def test_shap_is_reproducible_and_reports_a_missing_package(monkeypatch):
    pytest.importorskip("shap")
    net, rng = small_net(), np.random.default_rng(4)
    X, bg = rng.normal(size=(5, 6)), rng.normal(size=(20, 6))
    fn = lambda A: model_logit(net, A)
    a, _ = shap_values(fn, X, bg, 6, seed=1)
    b, _ = shap_values(fn, X, bg, 6, seed=1)
    c, _ = shap_values(fn, X, bg, 6, seed=2)
    assert np.allclose(a, b) and not np.allclose(a, c)
    import sys
    monkeypatch.setitem(sys.modules, "shap", None)                           # simulate 'not installed'
    with pytest.raises(ImportError, match="pip install shap"):
        shap_values(fn, X, bg, 6)


def test_shap_inside_the_cross_validation():
    pytest.importorskip("shap")
    cfg = copy.deepcopy(load_config(str(ROOT / "config.yaml")))
    cfg["data"]["source"] = "sklearn"
    cfg["seed"] = 8
    cfg["evaluation"].update(cv_folds=3, cv_repeats=1, inner_val_fraction=0.2, n_jobs=1)
    cfg["model"].update(hidden_layers=[6], activation="sigmoid", dropout=0.0, l2=0.0)
    cfg["training"].update(optimizer="adam", learning_rate=0.01, batch_size=32, max_epochs=8, early_stopping_patience=3, pos_weight=None)
    X, y = load_raw_data(cfg)
    names = list(X.columns)
    out = explain_cross_validate(build_ann, X, y, cfg, n_repeats=2, ig_steps=20, ks=(1,), n_random=2, shap_permutations=4, shap_background=20)
    sh, ig = out["shap"], out["ig"]
    assert sh.shape[0] == ig.shape[0] == len(X)
    assert (sh[["repeat", "fold", "row"]].to_numpy() == ig[["repeat", "fold", "row"]].to_numpy()).all()     # same patients, same order
    assert np.allclose(sh[names].sum(axis=1) + sh["shap_base"], sh["logit"], atol=1e-4)                     # efficiency in the pipeline
    # additivity makes group contributions exact: the sum of a group's SHAP values is the group's effect
    groups = feature_groups(names, "statistic")
    total = sum(sh[[names[i] for i in idx]].sum(axis=1) for idx in groups.values())
    assert np.allclose(total, sh[names].sum(axis=1))
    assert "shap" not in explain_cross_validate(build_ann, X, y, cfg, n_repeats=1, ig_steps=10, ks=(1,), n_random=1)   # off by default
