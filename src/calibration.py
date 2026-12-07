"""Probability calibration: metrics, reliability data and Platt recalibration.

A model is calibrated when 'P(malignant) = 0.8' is followed by a malignant diagnosis in about 80 %
of such cases. Ranking quality (AUC) and calibration are different properties: a monotone
recalibration never changes the AUC, but it changes what a fixed threshold such as 0.1 means.

Convention as everywhere: positive class = malignant. 'preds' tables are the output of
train.cross_validate_proba (ANN, with 'val' and 'test' rows) or baselines.*_proba (test rows only).
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

EPS = 1e-12
_LOGIT_CLIP = 1e-6          # probabilities are clipped to [1e-6, 1 - 1e-6] before taking logits


def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _LOGIT_CLIP, 1 - _LOGIT_CLIP)
    return np.log(p / (1 - p))


def brier_score(y_true, proba) -> float:
    """Mean squared error of the probabilities (0 = perfect; always predicting the base rate gives about 0.23 here)."""
    return float(np.mean((np.asarray(proba, dtype=float) - np.asarray(y_true)) ** 2))


def log_loss(y_true, proba) -> float:
    """Cross-entropy; punishes confident mistakes very hard."""
    p = np.clip(np.asarray(proba, dtype=float), EPS, 1 - EPS)
    y = np.asarray(y_true)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def expected_calibration_error(y_true, proba, n_bins: int = 10) -> float:
    """Weighted mean gap between predicted probability and observed frequency, in equal-width bins."""
    y, p = np.asarray(y_true), np.asarray(proba, dtype=float)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        mask = bins == b
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def calibration_slope_intercept(y_true, proba) -> tuple:
    """Fit y ~ logistic(intercept + slope * logit(p)). Calibrated: slope 1, intercept 0.

    slope < 1: overconfident (probabilities too extreme); slope > 1: underconfident.
    """
    model = LogisticRegression(C=1e6, max_iter=2000).fit(_logit(proba)[:, None], np.asarray(y_true))
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def reliability_table(y_true, proba, n_bins: int = 8) -> pd.DataFrame:
    """Observed frequency against mean predicted probability in equal-COUNT bins (most predictions
    sit near 0 or 1, so equal-width bins would leave most bins empty)."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(proba, dtype=float)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), q=n_bins, labels=False)
    out = df.groupby("bin").agg(mean_predicted=("p", "mean"), observed=("y", "mean"), n=("y", "size"))
    return out.reset_index(drop=True)


def calibration_by_fold(preds: pd.DataFrame) -> pd.DataFrame:
    """Brier score and log loss of every fold's test predictions."""
    rows = []
    for (rep, fold), g in preds[preds["split"] == "test"].groupby(["repeat", "fold"], sort=True):
        rows.append({"repeat": rep, "fold": fold, "brier": brier_score(g["y_true"], g["proba"]),
                     "log_loss": log_loss(g["y_true"], g["proba"])})
    return pd.DataFrame(rows)


def fit_platt(y_val, p_val, C: float = 1.0) -> LogisticRegression:
    """Platt scaling: a logistic regression from logit(p) to the label (two parameters)."""
    y = np.asarray(y_val)
    if len(np.unique(y)) < 2:
        raise ValueError("Platt scaling needs both classes in the calibration data")
    return LogisticRegression(C=C, max_iter=2000).fit(_logit(p_val)[:, None], y)


def apply_platt(model: LogisticRegression, proba) -> np.ndarray:
    return model.predict_proba(_logit(proba)[:, None])[:, 1]


def recalibrate_platt(preds: pd.DataFrame, C: float = 1.0) -> pd.DataFrame:
    """Recalibrate each fold's TEST probabilities with a Platt model fitted on that fold's VALIDATION rows.

    The test labels never influence the calibrator. Returns test rows only (same columns as preds).
    Caveat: for the ANN the validation rows were also used for early stopping, so they are slightly
    optimistic calibration data.
    """
    val = {k: g for k, g in preds[preds["split"] == "val"].groupby(["repeat", "fold"])}
    if not val:
        raise ValueError("preds has no 'val' rows: recalibration needs validation predictions (use cross_validate_proba)")
    frames = []
    for (rep, fold), g in preds[preds["split"] == "test"].groupby(["repeat", "fold"], sort=True):
        v = val[(rep, fold)]
        model = fit_platt(v["y_true"], v["proba"], C)
        frames.append(g.assign(proba=apply_platt(model, g["proba"].to_numpy())))
    return pd.concat(frames, ignore_index=True)
