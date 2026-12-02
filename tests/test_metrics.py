"""Tests for src/metrics.py using small hand-computed examples.

Run from the repo root:  python -m pytest
"""
import matplotlib

matplotlib.use("Agg")  # no window needed when testing
import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.metrics import (
    compute_metrics,
    plot_confusion_matrix,
    plot_roc_curve,
    statistical_comparison,
)

# Hand-computed example (positive = malignant = 1):
#   TP = 2, FN = 1, FP = 1, TN = 4
Y_TRUE = [1, 1, 1, 0, 0, 0, 0, 0]
Y_PRED = [1, 1, 0, 1, 0, 0, 0, 0]
# probabilities consistent with Y_PRED at threshold 0.5.
# AUC: 14 of the 15 (positive, negative) pairs are ranked correctly -> 14/15
Y_PROBA = [0.9, 0.8, 0.4, 0.6, 0.3, 0.2, 0.1, 0.05]


def test_confusion_counts():
    m = compute_metrics(Y_TRUE, Y_PRED)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (2, 1, 1, 4)


def test_hand_computed_metrics():
    m = compute_metrics(Y_TRUE, Y_PRED, Y_PROBA)
    assert m["accuracy"] == pytest.approx(6 / 8)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["f1"] == pytest.approx(2 / 3)
    assert m["specificity"] == pytest.approx(4 / 5)
    assert m["roc_auc"] == pytest.approx(14 / 15)


def test_recall_is_about_malignant_class():
    # Missing the one malignant case must give recall 0, not a high number
    m = compute_metrics([1, 0, 0, 0], [0, 0, 0, 0])
    assert m["recall"] == 0.0 and m["fn"] == 1 and m["accuracy"] == pytest.approx(0.75)


def test_perfect_and_all_wrong():
    perfect = compute_metrics([1, 0, 1, 0], [1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2])
    assert perfect["accuracy"] == perfect["recall"] == perfect["precision"] == perfect["roc_auc"] == 1.0
    wrong = compute_metrics([1, 0, 1, 0], [0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8])
    assert wrong["accuracy"] == 0.0 and wrong["roc_auc"] == 0.0


def test_no_positive_predictions_does_not_crash():
    m = compute_metrics([1, 0, 1, 0], [0, 0, 0, 0])
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["tp"] == 0


def test_roc_auc_is_nan_without_probabilities():
    assert np.isnan(compute_metrics(Y_TRUE, Y_PRED)["roc_auc"])


def test_metrics_are_plain_python_numbers():
    m = compute_metrics(Y_TRUE, Y_PRED, Y_PROBA)
    assert all(type(v) in (int, float) for v in m.values())


def test_plots_are_saved(tmp_path):
    cm_path, roc_path = tmp_path / "figs" / "cm.png", tmp_path / "figs" / "roc.png"
    fig1 = plot_confusion_matrix(Y_TRUE, Y_PRED, save_path=str(cm_path))
    fig2 = plot_roc_curve(Y_TRUE, Y_PROBA, save_path=str(roc_path))
    plt.close(fig1), plt.close(fig2)
    assert cm_path.exists() and roc_path.exists()


def test_comparison_identical_scores_not_significant():
    r = statistical_comparison([0.95, 0.96, 0.97], [0.95, 0.96, 0.97])
    assert r["p_value"] == 1.0 and r["significant"] is False and r["mean_diff"] == 0.0


def test_comparison_detects_consistent_improvement():
    b = np.linspace(0.90, 0.93, 10)
    a = b + 0.02 + np.linspace(0, 0.005, 10)       # a better in every one of 10 folds
    r = statistical_comparison(a, b)
    assert r["significant"] is True and r["p_value"] < 0.01 and r["mean_diff"] > 0


def test_comparison_mixed_differences_not_significant():
    a = [0.95, 0.94, 0.96, 0.93, 0.95, 0.94]
    b = [0.94, 0.95, 0.93, 0.96, 0.94, 0.95]
    assert statistical_comparison(a, b)["significant"] is False


def test_comparison_length_mismatch_raises():
    with pytest.raises(ValueError):
        statistical_comparison([0.9, 0.9], [0.9])


def test_summarize_cv_matches_hand_formula():
    import pandas as pd
    from scipy.stats import t

    from src.metrics import summarize_cv

    df = pd.DataFrame({"accuracy": [0.90, 1.00, 0.95, 0.95]})
    s = summarize_cv(df, n_splits=4, metrics=("accuracy",)).loc["accuracy"]
    n, var = 4, df["accuracy"].var(ddof=1)
    half = t.ppf(0.975, n - 1) * np.sqrt((1 / n + 1 / 3) * var)    # n_test/n_train = 1/(k-1) = 1/3
    assert s["mean"] == pytest.approx(0.95)
    assert s["ci95_low"] == pytest.approx(0.95 - half) and s["ci95_high"] == pytest.approx(0.95 + half)
    # corrected interval is wider than the naive one
    assert half > t.ppf(0.975, n - 1) * np.sqrt(var / n)


def test_summarize_cv_constant_scores_have_zero_width():
    import pandas as pd

    from src.metrics import summarize_cv

    s = summarize_cv(pd.DataFrame({"recall": [1.0] * 5}), n_splits=5, metrics=("recall",)).loc["recall"]
    assert s["std"] == 0 and s["ci95_low"] == s["ci95_high"] == 1.0
