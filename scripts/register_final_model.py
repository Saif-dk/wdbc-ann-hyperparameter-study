"""Build, save and register the final model.  Run from the repository root:

    python scripts/register_final_model.py            # build + save + register in MLflow
    python scripts/register_final_model.py --no-mlflow  # build + save only

Needs results/final_model_decision.json (written by notebook 10). Outputs, in config final_model.models_dir:
final_model.joblib, final_model_info.json, operating_points.csv, model_card.md, and a registry entry
(model_name, alias) in the local MLflow store.
"""
import argparse
import json
import math
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from src.baselines import cross_validate_sklearn_proba
from src.data import load_raw_data
from src.final_model import (build_model_card, calibration_summary, fit_final_pipeline, grid_sensitivity,
                             operating_points, tune_on_all_data)
from src.threshold import evaluate_thresholds
from src.metrics import summarize_cv
from src.utils import load_config, set_seed

LABELS = {"logreg": "Logistic regression (L2)", "svm": "RBF support vector machine (sigmoid-calibrated probabilities)"}


def _git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def build(config, results_dir: Path, models_dir: Path) -> dict:
    set_seed(config["seed"])
    fm = config["final_model"]
    X, y = load_raw_data(config)
    decision = json.loads((results_dir / "final_model_decision.json").read_text())
    candidate = decision["chosen"]

    # hyperparameters: the nested CV tuned by inner accuracy; on all data that criterion is nearly flat, so the
    # configured criterion decides, and both choices are reported
    p_acc, _ = tune_on_all_data(config, X, y, candidate, "accuracy")
    p_ll, inner = tune_on_all_data(config, X, y, candidate, "log_loss")
    criterion = fm["tuning_criterion"]
    params = p_ll if criterion == "log_loss" else p_acc
    tuning_text = (f"Regularization chosen by inner {config['nested']['inner_folds']}-fold cross-validated **{criterion.replace('_', ' ')}** over "
                   f"{len(inner)} configurations: {params}. The accuracy criterion used in the nested cross-validation would have chosen {p_acc} "
                   f"(log-loss criterion: {p_ll}).")
    pipe = fit_final_pipeline(config, X, y, candidate, params)
    sensitivity = grid_sensitivity(config, X, y, candidate)

    # out-of-fold predictions of the FINAL configuration (same probability scale as the delivered model), for
    # the operating points and calibration
    preds = cross_validate_sklearn_proba(candidate, params, X, y, config)
    preds_source = "cross-validated predictions of the final configuration (slightly optimistic: its regularization was tuned on all data)"
    ops = operating_points(preds, fm["cost_ratios"], fm["fine_thresholds"])
    half = evaluate_thresholds(preds, [0.5])
    final_cv = {"accuracy": float(half.accuracy.mean()), "recall": float(half.recall.mean()),
                "fn": float(half.fn.mean()), "fp": float(half.fp.mean())}

    cand = decision["candidates"][candidate]
    ci = None
    folds_path = results_dir / "metrics" / "nested_outer_folds.csv"
    if folds_path.exists():
        d = pd.read_csv(folds_path).query("candidate == @candidate").reset_index(drop=True)
        s = summarize_cv(d, config["evaluation"]["cv_folds"], metrics=("accuracy",)).loc["accuracy"]
        ci = [float(s["ci95_low"]), float(min(s["ci95_high"], 1.0))]
        cand = {**cand, "AUC": float(d["roc_auc"].mean())}

    info = {
        "model_name": fm["model_name"], "candidate": candidate, "candidate_label": LABELS[candidate], "params": params,
        "params_text": ", ".join(f"{k} = {v}" for k, v in params.items()), "n_samples": int(len(X)), "date": str(date.today()),
        "tuning_text": tuning_text, "final_cv": final_cv, "calibration": calibration_summary(preds),
        "tuning_choices": {"accuracy": p_acc, "log_loss": p_ll},
        "rule_fingerprint": decision["rule_fingerprint"], "selection_steps": decision["steps"],
        "candidates_text": ", ".join(f"{c} {v['accuracy']:.2%}" for c, v in decision["candidates"].items()),
        "nested_performance": cand, "accuracy_ci": ci, "n_outer_folds": config["evaluation"]["cv_folds"] * config["evaluation"]["cv_repeats"],
        "operating_points": ops.to_dict("records"), "default_cost_ratio": fm["default_cost_ratio"],
        "operating_points_source": preds_source, "feature_names": list(X.columns),
        "git_commit": _git_commit(),
    }
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, models_dir / "final_model.joblib")
    ops.to_csv(models_dir / "operating_points.csv", index=False)
    sensitivity.to_csv(models_dir / "regularization_sensitivity.csv", index=False)
    (models_dir / "final_model_info.json").write_text(json.dumps(info, indent=1))
    (models_dir / "model_card.md").write_text(build_model_card(info), encoding="utf-8")
    return {"pipe": pipe, "info": info, "X": X, "ops": ops, "inner": inner, "sensitivity": sensitivity}


def _metric_name(key: str) -> str:
    """MLflow only allows alphanumerics, _ - . space and / in metric names: map everything else to '_'."""
    name = str(key).replace("/", "_per_")
    name = re.sub(r"[^A-Za-z0-9_.\-]+", "_", name)
    return name.strip("_")


def _nested_metrics(perf: dict) -> dict:
    metrics = {}
    for k, v in perf.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            continue
        name = f"nested.{_metric_name(k)}"
        if name in metrics:
            print(f"warning: metric name collision after sanitizing, {k!r} -> {name!r}; keeping the first")
            continue
        metrics[name] = float(v)
    return metrics


def register(config, built: dict, models_dir: Path) -> str:
    import mlflow
    from mlflow import MlflowClient
    from mlflow.models import infer_signature

    fm, info, pipe, X = config["final_model"], built["info"], built["pipe"], built["X"]
    mlflow.set_tracking_uri(fm["tracking_uri"])
    mlflow.set_experiment(fm["experiment_name"])
    with mlflow.start_run(run_name=f"final-{info['candidate']}"):
        mlflow.log_params({"candidate": info["candidate"], **{f"param.{k}": v for k, v in info["params"].items()},
                           "n_samples": info["n_samples"], "rule_fingerprint": info["rule_fingerprint"]})
        mlflow.log_metrics(_nested_metrics(info["nested_performance"]))
        mlflow.set_tags({"git_commit": info["git_commit"], "decision": " ".join(info["selection_steps"])[:500]})
        for f in ("model_card.md", "operating_points.csv", "final_model_info.json", "regularization_sensitivity.csv"):
            mlflow.log_artifact(str(models_dir / f))
        sample = X.head(5)
        model_info = mlflow.sklearn.log_model(pipe, name="model", signature=infer_signature(sample, pipe.predict_proba(sample)[:, 1]),
                                              input_example=X.head(3), registered_model_name=fm["model_name"])
    version = model_info.registered_model_version
    MlflowClient().set_registered_model_alias(fm["model_name"], fm["alias"], str(version))
    return f"{fm['model_name']}@{fm['alias']} (version {version})"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    results = ROOT / "results"
    models = ROOT / cfg["final_model"]["models_dir"]
    built = build(cfg, results, models)
    print(f"final model: {built['info']['candidate']} {built['info']['params']}")
    print("regularization sensitivity (cross-validated):"); print(built["sensitivity"].round(4).to_string(index=False))
    print("operating points:"); print(built["ops"].round(3).to_string(index=False))
    print(f"saved to {models}")
    if not args.no_mlflow:
        try:
            print("registered:", register(cfg, built, models))
        except ImportError:
            print("MLflow is not installed (python -m pip install mlflow): the model was saved locally but not registered")
