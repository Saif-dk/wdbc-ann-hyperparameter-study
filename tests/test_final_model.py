"""Tests for src/final_model.py, scripts/register_final_model.py and app/streamlit_app.py.

Run from the repo root:  python -m pytest
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import load_raw_data
from src.final_model import (
    build_model_card, calibration_summary, fit_final_pipeline, grid_sensitivity, linear_contributions,
    operating_points, tune_on_all_data,
)
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="module")
def config():
    cfg = copy.deepcopy(load_config(str(ROOT / "config.yaml")))
    cfg["data"]["source"] = "sklearn"
    cfg["seed"] = 12
    cfg["evaluation"].update(cv_folds=3, cv_repeats=2, n_jobs=1)
    cfg["baselines"]["models"]["logreg"]["search_space"] = {"C": [0.01, 0.1, 1.0, 10.0]}
    cfg["nested"].update(inner_folds=3)
    return cfg


@pytest.fixture(scope="module")
def data(config):
    return load_raw_data(config)


# ---------- tuning, fitting, explanations ----------

def test_tuning_criteria_return_a_grid_value_and_are_deterministic(config, data):
    X, y = data
    grid = [c["C"] for c in [{"C": v} for v in config["baselines"]["models"]["logreg"]["search_space"]["C"]]]
    for criterion in ("accuracy", "log_loss"):
        p1, s1 = tune_on_all_data(config, X, y, "logreg", criterion)
        p2, _ = tune_on_all_data(config, X, y, "logreg", criterion)
        assert p1 == p2 and p1["C"] in grid and len(s1) == 4
    with pytest.raises(ValueError):
        tune_on_all_data(config, X, y, "logreg", "banana")
    with pytest.raises(ValueError):
        tune_on_all_data(config, X, y, "ann_paper", "accuracy")


def test_log_loss_criterion_prefers_the_better_calibrated_configuration(config, data):
    X, y = data
    _, scores = tune_on_all_data(config, X, y, "logreg", "log_loss")
    by_c = {json.loads(k.replace("'", '"'))["C"]: v for k, v in scores.items()}
    assert by_c[0.01] > by_c[1.0]                                  # a very strong penalty shrinks the probabilities too much


def test_pipeline_predicts_and_keeps_feature_names(config, data):
    X, y = data
    pipe = fit_final_pipeline(config, X, y, "logreg", {"C": 1.0})
    p = pipe.predict_proba(X)[:, 1]
    assert p.shape == (len(X),) and ((0 <= p) & (p <= 1)).all() and ((p >= 0.5) == y).mean() > 0.95
    assert list(pipe.feature_names_in_) == list(X.columns)


def test_linear_contributions_are_exact(config, data):
    X, y = data
    pipe = fit_final_pipeline(config, X, y, "logreg", {"C": 1.0})
    row = X.iloc[[7]]
    contrib = linear_contributions(pipe, row)
    logit = pipe.decision_function(row)[0]
    assert contrib["contribution"].sum() + pipe.named_steps["model"].intercept_[0] == pytest.approx(logit, abs=1e-9)
    mean_patient = pd.DataFrame([X.mean()], columns=X.columns)
    assert np.allclose(linear_contributions(pipe, mean_patient)["contribution"], 0.0, atol=1e-9)   # the average patient explains nothing
    svm = fit_final_pipeline(config, X, y, "svm", {"C": 1.0, "gamma": "scale"})
    with pytest.raises(ValueError):
        linear_contributions(svm, row)


def test_grid_sensitivity_and_calibration_summary(config, data):
    X, y = data
    table = grid_sensitivity(config, X, y, "logreg")
    assert len(table) == 4 and {"C", "accuracy", "recall", "brier", "log_loss", "calibration_slope"} <= set(table.columns)
    assert table["calibration_slope"].is_monotonic_decreasing          # larger C: less shrinkage, slope falls toward and below 1
    from src.baselines import cross_validate_sklearn_proba
    s = calibration_summary(cross_validate_sklearn_proba("logreg", {"C": 1.0}, X, y, config))
    assert 0 < s["brier"] < 0.1 and 0.5 < s["slope"] < 2


# ---------- operating points ----------

def test_operating_points_move_to_lower_thresholds_when_misses_cost_more(config, data):
    X, y = data
    from src.baselines import cross_validate_sklearn_proba
    preds = cross_validate_sklearn_proba("logreg", {"C": 1.0}, X, y, config)
    ops = operating_points(preds, [1, 5, 20], config["final_model"]["fine_thresholds"])
    assert ops["threshold"].is_monotonic_decreasing and ops["fn_per_fold"].is_monotonic_decreasing
    assert ops["fp_per_fold"].is_monotonic_increasing and (ops["recall_proxy"].between(0, 1)).all()
    assert (ops["cost_per_fold"] == ops["cost_ratio"] * ops["fn_per_fold"] + ops["fp_per_fold"]).all()


# ---------- model card ----------

def info_dict(config):
    ops = [{"cost_ratio": r, "threshold": t, "fn_per_fold": f, "fp_per_fold": p, "recall_proxy": 1 - f / 21}
           for r, t, f, p in [(1, 0.5, 0.8, 0.4), (10, 0.1, 0.2, 4.0)]]
    return {"model_name": "m", "candidate_label": "Logistic regression", "params_text": "C = 1.0", "n_samples": 569, "date": "2026-01-01",
            "rule_fingerprint": "abc123", "selection_steps": ["Step A.", "Step B."], "tuning_text": "Tuned.",
            "candidates_text": "logreg 97.75 %", "nested_performance": {"accuracy": 0.9775, "recall": 0.9555, "brier": 0.0205, "missed cancers/fold": 0.94},
            "accuracy_ci": [0.96, 0.99], "n_outer_folds": 50, "operating_points": ops, "default_cost_ratio": 10,
            "final_cv": {"accuracy": 0.977, "recall": 0.959, "fn": 0.86, "fp": 0.44},
            "calibration": {"brier": 0.02, "log_loss": 0.076, "slope": 1.1, "ece": 0.015}}


def test_model_card_contains_the_essentials():
    card = build_model_card(info_dict(None))
    for needle in ("Not a medical device", "abc123", "97.75%", "96.0% to 99.0%", "Known failure cases", "rows 40, 73, 135, 297",
                   "ROC-AUC | n/a", "placeholder"):
        assert needle in card


# ---------- script: build, register, load by alias ----------

@pytest.fixture(scope="module")
def built(config, tmp_path_factory):
    import register_final_model as rfm
    root = tmp_path_factory.mktemp("final")
    results, models = root / "results", root / "models"
    (results / "metrics").mkdir(parents=True)
    decision = {"chosen": "logreg", "rule_fingerprint": "abc123", "steps": ["Select: logreg."],
                "candidates": {"logreg": {"accuracy": 0.9775, "recall": 0.9555, "brier": 0.0205, "missed cancers/fold": 0.94},
                               "svm": {"accuracy": 0.9786, "recall": 0.9594, "brier": 0.0199, "missed cancers/fold": 0.86}}}
    (results / "final_model_decision.json").write_text(json.dumps(decision))
    cfg = copy.deepcopy(config)
    cfg["final_model"].update(tuning_criterion="log_loss")
    return rfm, cfg, rfm.build(cfg, results, models), models


def test_build_writes_all_artifacts(built):
    _, cfg, out, models = built
    for f in ("final_model.joblib", "final_model_info.json", "operating_points.csv", "model_card.md", "regularization_sensitivity.csv"):
        assert (models / f).exists()
    info = json.loads((models / "final_model_info.json").read_text())
    assert info["candidate"] == "logreg" and len(info["feature_names"]) == 30 and set(info["tuning_choices"]) == {"accuracy", "log_loss"}
    assert info["params"] == info["tuning_choices"]["log_loss"]
    assert "Model card" in (models / "model_card.md").read_text(encoding="utf-8")


def test_registry_round_trip(built, tmp_path):
    pytest.importorskip("mlflow")
    rfm, cfg, out, models = built
    cfg = copy.deepcopy(cfg)
    cfg["final_model"]["tracking_uri"] = f"sqlite:///{tmp_path / 'mlflow.db'}"
    label = rfm.register(cfg, out, models)
    assert "champion" in label and "version 1" in label
    import mlflow
    mlflow.set_tracking_uri(cfg["final_model"]["tracking_uri"])
    loaded = mlflow.sklearn.load_model(f"models:/{cfg['final_model']['model_name']}@{cfg['final_model']['alias']}")
    X = out["X"]
    assert np.allclose(loaded.predict_proba(X)[:, 1], out["pipe"].predict_proba(X)[:, 1])


# ---------- the app ----------

def test_app_runs_and_scores_presets(built, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    _, _, _, models = built
    monkeypatch.setenv("WDBC_MODELS_DIR", str(models))
    monkeypatch.setenv("WDBC_USE_REGISTRY", "0")
    at = testing.AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=90).run()
    assert not at.exception
    prob = lambda: float(next(m for m in at.metric if m.label == "Probability of malignancy").value.strip("%")) / 100
    p_avg = prob()
    at.selectbox(key="preset").select("Typical malignant tumour").run()
    assert not at.exception and prob() > 0.95
    at.selectbox(key="preset").select("Typical benign tumour").run()
    assert prob() < 0.05 and p_avg < 0.9
    at.selectbox(key="preset").select("Hard case: row 297 (malignant, looks benign)").run()
    assert prob() < 0.1                                                         # the known failure case is reproduced and explained
    assert len(at.number_input) == 30 and any("Research demonstration" in w.value for w in at.warning)
