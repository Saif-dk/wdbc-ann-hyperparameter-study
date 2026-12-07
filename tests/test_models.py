"""Tests for src/models.py and src/train.py.

Run from the repo root:  python -m pytest
"""
import copy
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from src.models import build_ann
from src.train import predict_proba, train_model
from src.utils import load_config, set_seed

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def config():
    cfg = copy.deepcopy(load_config(str(ROOT / "config.yaml")))
    # small, fast settings that do not depend on whatever is in config.yaml
    cfg["seed"] = 0
    cfg["model"].update(hidden_layers=[15], activation="sigmoid", dropout=0.0, l2=0.0)
    cfg["training"].update(optimizer="adam", learning_rate=0.01, batch_size=16,
                           max_epochs=60, early_stopping_patience=10)
    return cfg


@pytest.fixture()
def toy():
    """Linearly separable-ish 2-class data with 30 features."""
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    X = rng.normal(size=(200, 30)) + y[:, None] * 1.5
    return X[:140], y[:140], X[140:], y[140:]


def test_output_shape_and_parameter_count(config):
    model = build_ann(30, config)
    out = model(torch.zeros(7, 30))
    assert out.shape == (7, 1)
    # 30*15 + 15 (hidden) + 15*1 + 1 (output) = 481
    assert sum(p.numel() for p in model.parameters()) == 481


def test_architecture_follows_config(config):
    config["model"]["hidden_layers"] = [16, 8]
    config["model"]["dropout"] = 0.3
    model = build_ann(30, config)
    assert sum(isinstance(m, nn.Linear) for m in model) == 3
    assert sum(isinstance(m, nn.Dropout) for m in model) == 2


def test_unknown_activation_raises(config):
    config["model"]["activation"] = "banana"
    with pytest.raises(ValueError):
        build_ann(30, config)


def test_same_seed_gives_same_initial_weights(config):
    set_seed(1)
    a = build_ann(30, config)
    set_seed(1)
    b = build_ann(30, config)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))


def test_training_reduces_loss_and_learns(config, toy):
    Xtr, ytr, Xva, yva = toy
    set_seed(0)
    model, hist = train_model(build_ann(30, config), Xtr, ytr, Xva, yva, config)
    assert hist["train_loss"][-1] < hist["train_loss"][0]
    assert hist["val_accuracy"][hist["best_epoch"]] > 0.9
    assert len(hist["train_loss"]) == len(hist["val_loss"]) == hist["stopped_epoch"]


def test_early_stopping_triggers(config, toy):
    Xtr, ytr, Xva, yva = toy
    config["training"].update(max_epochs=500, early_stopping_patience=3, learning_rate=0.05)
    set_seed(0)
    _, hist = train_model(build_ann(30, config), Xtr, ytr, Xva, yva, config)
    assert hist["stopped_epoch"] < 500


def test_best_weights_are_restored(config, toy):
    """After training, the model must be the best-epoch model, not the last-epoch one."""
    Xtr, ytr, Xva, yva = toy
    set_seed(0)
    model, hist = train_model(build_ann(30, config), Xtr, ytr, Xva, yva, config)
    p = predict_proba(model, Xva)
    eps = 1e-7
    loss = -np.mean(yva * np.log(p + eps) + (1 - yva) * np.log(1 - p + eps))
    assert loss == pytest.approx(min(hist["val_loss"]), abs=1e-3)


def test_training_is_reproducible(config, toy):
    Xtr, ytr, Xva, yva = toy
    probs = []
    for _ in range(2):
        set_seed(5)
        model, _ = train_model(build_ann(30, config), Xtr, ytr, Xva, yva, config)
        probs.append(predict_proba(model, Xva))
    assert np.allclose(probs[0], probs[1])


def test_predict_proba_range_and_shape(config, toy):
    Xtr, ytr, Xva, yva = toy
    set_seed(0)
    model, _ = train_model(build_ann(30, config), Xtr, ytr, Xva, yva, config)
    p = predict_proba(model, Xva)
    assert p.shape == (len(Xva),) and p.min() >= 0 and p.max() <= 1


def test_unknown_optimizer_raises(config, toy):
    Xtr, ytr, Xva, yva = toy
    config["training"]["optimizer"] = "banana"
    with pytest.raises(ValueError):
        train_model(build_ann(30, config), Xtr, ytr, Xva, yva, config)


# ---------- class weights ----------

def _imbalanced(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)                    # 20 % positives
    X = rng.normal(size=(n, 30)) + y[:, None] * 0.8          # overlapping classes
    return X[:280], y[:280], X[280:], y[280:]


def test_resolve_pos_weight():
    from src.train import _resolve_pos_weight
    assert _resolve_pos_weight(None, [0, 1]) is None
    assert _resolve_pos_weight(3, [0, 1]) == 3.0
    assert _resolve_pos_weight("balanced", [0, 0, 0, 1]) == 3.0     # n_neg / n_pos
    for bad in ("banana", 0, -2, True):
        with pytest.raises(ValueError):
            _resolve_pos_weight(bad, [0, 1])


def test_pos_weight_makes_the_model_flag_more_positives(config):
    Xtr, ytr, Xva, yva = _imbalanced()
    rates = {}
    for w in (None, 10):
        cfg = copy.deepcopy(config)
        cfg["training"].update(pos_weight=w, max_epochs=40, early_stopping_patience=40)
        set_seed(0)
        model, _ = train_model(build_ann(30, cfg), Xtr, ytr, Xva, yva, cfg)
        rates[w] = (predict_proba(model, Xva) >= 0.5).mean()
    assert rates[10] > rates[None]                                    # more cancers flagged (more recall)
