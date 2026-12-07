"""Non-ANN comparison models, trained and evaluated with EXACTLY the same folds as the ANN.

Models: logistic regression ('logreg'), RBF support vector machine ('svm'), random forest
('random_forest') and gradient boosting ('gradient_boosting'). Each one is
tuned with the same protocol as the ANN in Step 7 (an exhaustive grid scored by repeated
stratified CV with 5 folds x 2 repeats), so the comparison is not against a weak baseline.

Same-fold guarantee: folds come from train._cv_splits (same seed), fold seeds are
config['seed'] + fold index, and the scaler is fitted on training samples only.

train_on controls which samples a fold's model is fitted on:
    'full'  : the whole training part of the fold (standard use of a classical model)
    'inner' : only the inner-training part, i.e. the same samples the ANN is trained on
              (the ANN keeps 15 % of the training part for early stopping).
"""

import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from src.data import build_preprocessor
from src.metrics import compute_metrics
from src.train import _cv_splits, _launch_folds, _prepare_fold

MODELS = ("logreg", "svm", "random_forest", "gradient_boosting")


def make_estimator(name: str, params: dict, seed: int):
    """Build a scikit-learn classifier from a parameter dict (max_depth 0 means 'no limit')."""
    p = dict(params)
    if name == "logreg":
        return LogisticRegression(C=float(p["C"]), max_iter=5000)
    if name == "svm":
        gamma = p["gamma"] if isinstance(p["gamma"], str) else float(p["gamma"])
        # probabilities via sigmoid (Platt) calibration with internal 5-fold CV; replaces the deprecated
        # SVC(probability=True) with the same method
        svc = SVC(C=float(p["C"]), gamma=gamma, kernel="rbf", random_state=seed)
        return CalibratedClassifierCV(svc, method="sigmoid", cv=5, ensemble=False)
    if name == "random_forest":
        depth = None if p["max_depth"] in (0, None) else int(p["max_depth"])
        max_features = p["max_features"] if isinstance(p["max_features"], str) else float(p["max_features"])
        return RandomForestClassifier(n_estimators=int(p["n_estimators"]), max_depth=depth, max_features=max_features,
                                      min_samples_leaf=int(p["min_samples_leaf"]), random_state=seed, n_jobs=1)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=int(p["n_estimators"]), learning_rate=float(p["learning_rate"]),
                                          max_depth=int(p["max_depth"]), subsample=float(p["subsample"]), random_state=seed)
    raise ValueError(f"Unknown model {name!r}; choose from {MODELS}")


def _run_fold_sklearn(spec, X, y, train_idx, test_idx, config, repeat, fold, fold_seed, train_on="full"):
    """Fit one classical model on one fold; return the test-fold probabilities."""
    name, params = spec["name"], spec["params"]
    X_arr, y_arr = np.asarray(X, dtype=np.float32), np.asarray(y)
    if train_on == "inner":
        A_tr, y_tr, _, _, A_te, y_te, _ = _prepare_fold(X, y, train_idx, test_idx, config, fold_seed)
    elif train_on == "full":
        pre = build_preprocessor(config).fit(X_arr[train_idx], y_arr[train_idx])
        A_tr, y_tr = pre.transform(X_arr[train_idx]), y_arr[train_idx]
        A_te, y_te = pre.transform(X_arr[test_idx]), y_arr[test_idx]
    else:
        raise ValueError("train_on must be 'full' or 'inner'")

    model = make_estimator(name, params, fold_seed).fit(A_tr, y_tr)
    return {"repeat": repeat, "fold": fold, "test_idx": np.asarray(test_idx), "y_test": y_te,
            "p_test": model.predict_proba(A_te)[:, 1]}


def _fold_results(name, params, X, y, config, n_jobs, train_on):
    return _launch_folds(_run_fold_sklearn, {"name": name, "params": params}, X, y, config, n_jobs, train_on=train_on)


def cross_validate_sklearn(name: str, params: dict, X, y, config: dict, n_jobs=None,
                           threshold: float = 0.5, train_on: str = "full") -> pd.DataFrame:
    """Repeated stratified CV for a classical model; one row of metrics per fold.

    Columns: repeat, fold, accuracy, precision, recall, f1, specificity, roc_auc, tn, fp, fn, tp
    (same as train.cross_validate, without epochs_run).
    """
    rows = []
    for r in _fold_results(name, params, X, y, config, n_jobs, train_on):
        m = compute_metrics(r["y_test"], (r["p_test"] >= threshold).astype(int), r["p_test"])
        m.update(repeat=r["repeat"], fold=r["fold"])
        rows.append(m)
    return pd.DataFrame(rows)[["repeat", "fold", "accuracy", "precision", "recall", "f1", "specificity",
                               "roc_auc", "tn", "fp", "fn", "tp"]]


def cross_validate_sklearn_proba(name: str, params: dict, X, y, config: dict, n_jobs=None,
                                 train_on: str = "full") -> pd.DataFrame:
    """Same folds, but return the predicted probabilities (test rows only).

    Columns: repeat, fold, split ('test'), row, y_true, proba: the format expected by
    threshold.evaluate_thresholds, like train.cross_validate_proba.
    """
    frames = []
    for r in _fold_results(name, params, X, y, config, n_jobs, train_on):
        frames.append(pd.DataFrame({"repeat": r["repeat"], "fold": r["fold"], "split": "test", "row": r["test_idx"],
                                    "y_true": r["y_test"].astype(int), "proba": r["p_test"]}))
    return pd.concat(frames, ignore_index=True)


class SklearnTrialEvaluator:
    """Score a parameter dict of a classical model by repeated CV (default 5 x 2), with caching.

    Same interface as tuning.TrialEvaluator, so tuning.grid_search / random_search /
    optuna_search / taguchi_search work on it unchanged. Each result keeps its original
    wall time, so a search is charged the real cost of every distinct configuration.
    """

    METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "fn", "fp")

    def __init__(self, name, X, y, base_config, metric="accuracy", cv_folds=5, cv_repeats=2,
                 n_jobs=None, train_on="full"):
        self.name, self.X, self.y, self.base_config = name, X, y, base_config
        self.metric, self.cv_folds, self.cv_repeats = metric, cv_folds, cv_repeats
        self.n_jobs, self.train_on = n_jobs, train_on
        self.cache, self.n_computed = {}, 0

    def __call__(self, params: dict) -> dict:
        key = tuple(sorted(params.items()))
        if key in self.cache:
            return self.cache[key]
        cfg = {**self.base_config, "evaluation": {**self.base_config["evaluation"],
                                                   "cv_folds": self.cv_folds, "cv_repeats": self.cv_repeats}}
        start = time.perf_counter()
        folds = cross_validate_sklearn(self.name, params, self.X, self.y, cfg, n_jobs=self.n_jobs,
                                       train_on=self.train_on)
        seconds = time.perf_counter() - start
        result = {"score": float(folds[self.metric].mean()), "fold_scores": folds[self.metric].to_numpy(dtype=float),
                  "seconds": seconds, "metrics": {m: float(folds[m].mean()) for m in self.METRICS}}
        self.cache[key] = result
        self.n_computed += 1
        return result
