"""Evaluation metrics and plots.

Convention used everywhere in this project:
    positive class (1) = MALIGNANT, negative class (0) = BENIGN.
So recall = fraction of cancers caught, and a false negative = a missed cancer.

y_proba always means the predicted probability of the POSITIVE class (malignant),
as a 1-D array.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
from scipy.stats import wilcoxon
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

CLASS_NAMES = ["benign", "malignant"]


def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Return a flat dict of all required metrics (plain Python numbers).

    Keys: accuracy, precision, recall, f1, specificity, roc_auc, tn, fp, fn, tp.
    roc_auc is NaN when y_proba is not given. Values are plain floats/ints so the
    dict can be passed straight to utils.log_run (CSV / MLflow).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # labels=[0, 1] forces a 2x2 matrix even if a class is absent from y_pred
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        # zero_division=0: if the model never predicts "malignant", precision is 0
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0,
        "roc_auc": float("nan") if y_proba is None else roc_auc_score(y_true, y_proba),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }
    return {k: (int(v) if k in {"tn", "fp", "fn", "tp"} else float(v)) for k, v in metrics.items()}


def _finish(fig, save_path):
    """Save the figure if a path is given (creating folders as needed)."""
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_confusion_matrix(y_true, y_pred, save_path: str | None = None, title: str = "Confusion matrix"):
    """Plot the confusion matrix (rows = true class, columns = predicted); return the Figure."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    return _finish(fig, save_path)


def plot_roc_curve(y_true, y_proba, save_path: str | None = None, label: str = "model"):
    """Plot the ROC curve with its AUC in the legend; return the Figure."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, label=f"{label} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray", label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return _finish(fig, save_path)


def statistical_comparison(scores_a, scores_b, alpha: float = 0.05) -> dict:
    """Paired Wilcoxon signed-rank test between two models' scores.

    scores_a[i] and scores_b[i] must come from the SAME CV fold / repeat, so the
    comparison is paired. Returns n, mean_diff (a - b), statistic, p_value,
    significant (p < alpha).

    Caveat for the report: CV training sets overlap, so scores are not fully
    independent and the p-value is somewhat optimistic. Treat it as supporting
    evidence together with the mean difference, not as proof.
    """
    a, b = np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("scores_a and scores_b must have the same length (paired scores).")

    diff = a - b
    if np.allclose(diff, 0):
        # Wilcoxon is undefined when every difference is zero: no evidence of a difference
        statistic, p_value = 0.0, 1.0
    else:
        res = wilcoxon(a, b)
        statistic, p_value = float(res.statistic), float(res.pvalue)

    return {
        "n": int(a.size),
        "mean_diff": float(diff.mean()),
        "statistic": statistic,
        "p_value": p_value,
        "significant": bool(p_value < alpha),
    }


def summarize_cv(per_fold: pd.DataFrame, n_splits: int,
                 metrics=("accuracy", "precision", "recall", "f1", "roc_auc", "fn", "fp")) -> pd.DataFrame:
    """Summarize per-fold CV results: mean, std, min, max and a 95% confidence interval.

    The CI uses the Nadeau-Bengio correction for resampled CV: fold scores share
    training data, so a naive CI (std / sqrt(n)) is far too narrow. With n scores
    from k-fold CV, the variance of the mean is estimated as
        (1/n + n_test/n_train) * s^2,   n_test/n_train = 1/(k-1)
    and the t distribution with n-1 degrees of freedom is used.
    """
    n = len(per_fold)
    ratio = 1.0 / (n_splits - 1)
    t_crit = t_dist.ppf(0.975, df=n - 1)
    rows = {}
    for name in metrics:
        v = per_fold[name].astype(float)
        s2 = v.var(ddof=1)
        half = t_crit * np.sqrt((1.0 / n + ratio) * s2)
        rows[name] = {"mean": v.mean(), "std": np.sqrt(s2), "min": v.min(), "max": v.max(),
                      "ci95_low": v.mean() - half, "ci95_high": v.mean() + half}
    return pd.DataFrame(rows).T
