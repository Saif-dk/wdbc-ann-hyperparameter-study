"""Tests for src/calibration.py, threshold.error_counts and tuning.best_params_from_csv.

Run from the repo root:  python -m pytest
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.calibration import (
    apply_platt, brier_score, calibration_by_fold, calibration_slope_intercept,
    expected_calibration_error, fit_platt, log_loss, recalibrate_platt, reliability_table,
)
from src.threshold import error_counts, evaluate_thresholds
from src.tuning import best_params_from_csv


def simulate(n=4000, sharpen=1.0, seed=0):
    """True probabilities q; labels drawn from q; the model reports sigmoid(sharpen * logit(q))."""
    rng = np.random.default_rng(seed)
    q = 1 / (1 + np.exp(-rng.normal(0, 2.0, n)))
    y = (rng.random(n) < q).astype(int)
    p = 1 / (1 + np.exp(-sharpen * np.log(q / (1 - q))))
    return y, p


# ---------- metrics ----------

def test_brier_and_log_loss_known_values():
    assert brier_score([1, 0], [0.8, 0.3]) == pytest.approx((0.04 + 0.09) / 2)
    assert log_loss([1, 0], [0.8, 0.3]) == pytest.approx(-(np.log(0.8) + np.log(0.7)) / 2)
    assert brier_score([1, 0], [1.0, 0.0]) == 0.0
    assert np.isfinite(log_loss([1], [0.0]))                      # clipped, not infinite
    assert log_loss([1, 0], [0.99, 0.01]) < log_loss([1, 0], [0.7, 0.3])


def test_ece_zero_when_calibrated_and_large_when_overconfident():
    y, p = simulate(sharpen=1.0)
    assert expected_calibration_error(y, p) < 0.03
    y, p_over = simulate(sharpen=3.0)                              # same ranking, too extreme
    assert expected_calibration_error(y, p_over) > 0.10
    assert expected_calibration_error([1, 1], [0.7, 0.7]) == pytest.approx(0.3)


def test_slope_identifies_over_and_underconfidence():
    y, p = simulate(sharpen=1.0)
    slope, intercept = calibration_slope_intercept(y, p)
    assert slope == pytest.approx(1.0, abs=0.12) and abs(intercept) < 0.15
    assert calibration_slope_intercept(*simulate(sharpen=2.0))[0] == pytest.approx(0.5, abs=0.1)   # overconfident
    assert calibration_slope_intercept(*simulate(sharpen=0.5))[0] == pytest.approx(2.0, abs=0.3)   # underconfident


def test_reliability_table():
    y, p = simulate(sharpen=1.0)
    t = reliability_table(y, p, n_bins=8)
    assert len(t) == 8 and t["n"].sum() == len(y) and t["mean_predicted"].is_monotonic_increasing
    assert np.allclose(t["observed"], t["mean_predicted"], atol=0.08)       # calibrated data lies on the diagonal


# ---------- Platt recalibration ----------

def make_preds(sharpen=3.0, n_folds=4, seed=0):
    frames = []
    for fold in range(n_folds):
        for split, n in (("val", 300), ("test", 300)):
            y, p = simulate(n=n, sharpen=sharpen, seed=seed + 10 * fold + (split == "test"))
            frames.append(pd.DataFrame({"repeat": 0, "fold": fold, "split": split, "row": np.arange(n),
                                        "y_true": y, "proba": p}))
    return pd.concat(frames, ignore_index=True)


def test_platt_recalibration_improves_calibration_and_keeps_ranking():
    preds = make_preds(sharpen=3.0)
    raw = preds[preds["split"] == "test"].reset_index(drop=True)
    cal = recalibrate_platt(preds)
    assert len(cal) == len(raw)
    assert log_loss(cal["y_true"], cal["proba"]) < log_loss(raw["y_true"], raw["proba"])
    assert expected_calibration_error(cal["y_true"], cal["proba"]) < expected_calibration_error(raw["y_true"], raw["proba"])
    # each fold gets its own monotone transform, so the AUC of every fold is unchanged
    # (the AUC of predictions pooled across folds can change slightly, because the folds use different transforms)
    for fold in range(4):
        r, c = raw[raw["fold"] == fold], cal[cal["fold"] == fold]
        assert roc_auc_score(c["y_true"], c["proba"]) == pytest.approx(roc_auc_score(r["y_true"], r["proba"]), abs=1e-9)


def test_recalibration_does_not_use_test_labels():
    preds = make_preds()
    a = recalibrate_platt(preds)["proba"].to_numpy()
    tampered = preds.copy()
    mask = tampered["split"] == "test"
    tampered.loc[mask, "y_true"] = 1 - tampered.loc[mask, "y_true"]
    assert np.allclose(recalibrate_platt(tampered)["proba"].to_numpy(), a)


def test_recalibration_errors():
    preds = make_preds()
    with pytest.raises(ValueError):
        recalibrate_platt(preds[preds["split"] == "test"])           # no validation rows
    with pytest.raises(ValueError):
        fit_platt([1, 1, 1], [0.6, 0.7, 0.8])                        # one class only
    model = fit_platt(*simulate(n=500, sharpen=2.0))
    assert apply_platt(model, [0.1, 0.9]).shape == (2,)


def test_calibration_by_fold_columns():
    t = calibration_by_fold(make_preds(sharpen=1.0))
    assert len(t) == 4 and {"brier", "log_loss"} <= set(t.columns) and t["brier"].between(0, 1).all()


# ---------- fast error counts ----------

def test_error_counts_match_evaluate_thresholds():
    preds = make_preds(sharpen=1.5)
    thr = [0.05, 0.2, 0.5, 0.8]
    fast = error_counts(preds, thr).sort_values(["repeat", "fold", "threshold"]).reset_index(drop=True)
    slow = evaluate_thresholds(preds, thr).sort_values(["repeat", "fold", "threshold"]).reset_index(drop=True)
    assert (fast["fn"].to_numpy() == slow["fn"].to_numpy()).all() and (fast["fp"].to_numpy() == slow["fp"].to_numpy()).all()


def test_error_counts_monotonic_and_boundary_rule():
    preds = pd.DataFrame({"repeat": 0, "fold": 0, "split": "test", "row": range(4), "y_true": [1, 1, 0, 0],
                          "proba": [0.5, 0.2, 0.5, 0.1]})
    out = error_counts(preds, [0.2, 0.5, 0.6]).set_index("threshold")
    assert out.loc[0.5, "fn"] == 1 and out.loc[0.5, "fp"] == 1        # proba == threshold counts as malignant
    assert out.loc[0.2, "fn"] == 0 and out.loc[0.6, "fn"] == 2 and out.loc[0.6, "fp"] == 0


# ---------- best parameters from a saved trials table ----------

def test_best_params_from_csv_restores_types(tmp_path):
    df = pd.DataFrame({"trial": [1, 2, 3], "C": [1.0, 3.0, 3.0], "gamma": ["scale", "0.001", "scale"],
                       "n": [10, 20, 30], "activation": ["relu", "tanh", "tanh"], "score": [0.9, 0.97, 0.95]})
    path = tmp_path / "trials.csv"
    df.to_csv(path, index=False)
    p = best_params_from_csv(str(path), ["C", "gamma", "n", "activation"])
    assert p == {"C": 3.0, "gamma": 0.001, "n": 20, "activation": "tanh"}
    assert isinstance(p["gamma"], float) and isinstance(p["n"], int)
    df.loc[1, "score"] = 0.99
    df.loc[2, "score"] = 0.99                                            # tie: the first best row wins
    df.to_csv(path, index=False)
    assert best_params_from_csv(str(path), ["gamma"])["gamma"] == 0.001
