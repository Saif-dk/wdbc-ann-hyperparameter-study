"""Decision thresholds and cost-based evaluation, computed from stored probabilities.

Convention (same as everywhere): positive class = MALIGNANT. A false negative (FN) is a
missed cancer, a false positive (FP) is a false alarm.

Rule that protects the evaluation: a threshold is ALWAYS chosen on a fold's inner
validation rows (split == 'val') and only APPLIED to that fold's test rows. The test rows
never influence the choice.

A 'predictions' table is the output of train.cross_validate_proba:
columns repeat, fold, split ('val' / 'test'), row, y_true, proba.
"""

import numpy as np
import pandas as pd

from src.metrics import compute_metrics

# candidate thresholds scanned by select_threshold
CANDIDATES = np.round(np.linspace(0.02, 0.98, 49), 4)


def fbeta(tp: float, fp: float, fn: float, beta: float = 2.0) -> float:
    """F-beta from counts. beta > 1 weights recall more than precision (beta = 2: recall counts 4x)."""
    b2 = beta ** 2
    denom = (1 + b2) * tp + b2 * fn + fp
    return float((1 + b2) * tp / denom) if denom > 0 else 0.0


def _counts(y: np.ndarray, pred: np.ndarray):
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    return tp, fp, fn


def select_threshold(y_true, proba, policy: str = "fbeta", beta: float = 2.0,
                     target_recall: float = 0.98, candidates=None) -> float:
    """Choose a decision threshold from validation data.

    policy='fbeta'         : the threshold maximizing F-beta (default beta = 2, recall-weighted);
                             ties are broken toward 0.5.
    policy='recall_target' : the LARGEST threshold (fewest false alarms) that still reaches
                             target_recall on these data; if none does, the smallest candidate.

    With no positives or no negatives in y_true the choice is undefined and 0.5 is returned.
    Validation sets are small (about 30 malignant cases), so the result is noisy.
    """
    y, p = np.asarray(y_true).astype(int), np.asarray(proba, dtype=float)
    cands = CANDIDATES if candidates is None else np.asarray(candidates, dtype=float)
    if y.sum() == 0 or y.sum() == len(y):
        return 0.5

    counts = [_counts(y, (p >= c).astype(int)) for c in cands]
    if policy == "fbeta":
        scores = np.array([fbeta(tp, fp, fn, beta) for tp, fp, fn in counts])
        tied = cands[scores >= scores.max() - 1e-12]
        return float(tied[np.argmin(np.abs(tied - 0.5))])
    if policy == "recall_target":
        recalls = np.array([tp / (tp + fn) for tp, fp, fn in counts])
        feasible = cands[recalls >= target_recall - 1e-12]
        return float(feasible.max()) if len(feasible) else float(cands.min())
    raise ValueError(f"Unknown policy {policy!r}; use 'fbeta' or 'recall_target'.")


def _fold_metrics(y, p, thr, repeat, fold) -> dict:
    m = compute_metrics(y, (p >= thr).astype(int), p)
    m["f2"] = fbeta(m["tp"], m["fp"], m["fn"], 2.0)
    m.update(repeat=repeat, fold=fold, threshold=float(thr))
    return m


def evaluate_thresholds(preds: pd.DataFrame, thresholds) -> pd.DataFrame:
    """Per-fold test metrics for each FIXED threshold (chosen a priori, not from the data).

    Returns one row per (fold, threshold) with the usual metrics plus f2 and threshold.
    """
    test = preds[preds["split"] == "test"]
    rows = []
    for (rep, fold), g in test.groupby(["repeat", "fold"], sort=True):
        y, p = g["y_true"].to_numpy(), g["proba"].to_numpy()
        rows += [_fold_metrics(y, p, thr, rep, fold) for thr in thresholds]
    return pd.DataFrame(rows)


def evaluate_policy(preds: pd.DataFrame, policy: str = "fbeta", **kwargs) -> pd.DataFrame:
    """Per-fold test metrics when each fold's threshold is selected on ITS validation rows.

    The test rows are used only to report the metrics, never to choose the threshold.
    """
    val = {k: g for k, g in preds[preds["split"] == "val"].groupby(["repeat", "fold"])}
    rows = []
    for (rep, fold), g in preds[preds["split"] == "test"].groupby(["repeat", "fold"], sort=True):
        v = val[(rep, fold)]
        thr = select_threshold(v["y_true"], v["proba"], policy, **kwargs)
        rows.append(_fold_metrics(g["y_true"].to_numpy(), g["proba"].to_numpy(), thr, rep, fold))
    return pd.DataFrame(rows)


def expected_cost(per_fold: pd.DataFrame, fn_cost: float) -> pd.Series:
    """Cost of the errors in each fold, in units of ONE false alarm.

    cost = fn_cost * FN + FP. With fn_cost = 10, one missed cancer is as bad as ten false
    alarms. The right operating point depends on this ratio, which is a clinical judgment.
    """
    return fn_cost * per_fold["fn"] + per_fold["fp"]


def error_counts(preds: pd.DataFrame, thresholds) -> pd.DataFrame:
    """Missed cancers (fn) and false alarms (fp) per fold for MANY thresholds, computed fast by sorting.

    A case is called malignant when proba >= threshold. Returns one row per (fold, threshold):
    repeat, fold, threshold, fn, fp. Equivalent to evaluate_thresholds for these two columns, but
    cheap enough for a fine grid of hundreds of thresholds.
    """
    thr = np.asarray(thresholds, dtype=float)
    frames = []
    for (rep, fold), g in preds[preds["split"] == "test"].groupby(["repeat", "fold"], sort=True):
        y, p = g["y_true"].to_numpy(), g["proba"].to_numpy()
        pos, neg = np.sort(p[y == 1]), np.sort(p[y == 0])
        frames.append(pd.DataFrame({
            "repeat": rep, "fold": fold, "threshold": thr,
            "fn": np.searchsorted(pos, thr, side="left"),                 # malignant cases with proba < t
            "fp": len(neg) - np.searchsorted(neg, thr, side="left"),      # benign cases with proba >= t
        }))
    return pd.concat(frames, ignore_index=True)
