"""Evaluation metrics and plots.

Required: Accuracy, Precision, Recall, F1-score, Confusion Matrix, ROC-AUC.
Recommended extras: PR curve, Brier score, calibration curve, confidence intervals.
"""


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    """Return a dict of all required metrics."""
    # TODO
    raise NotImplementedError


def plot_confusion_matrix(y_true, y_pred, save_path: str | None = None):
    """Plot and optionally save the confusion matrix."""
    # TODO
    raise NotImplementedError


def plot_roc_curve(y_true, y_proba, save_path: str | None = None):
    """Plot and optionally save the ROC curve with AUC."""
    # TODO
    raise NotImplementedError


def statistical_comparison(scores_a, scores_b) -> dict:
    """Paired test (e.g. Wilcoxon) between two models' CV scores."""
    # TODO
    raise NotImplementedError
