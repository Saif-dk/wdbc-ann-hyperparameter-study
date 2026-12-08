"""Explainability for the ANN: integrated gradients, grouped permutation importance, ablation.

Conventions: positive class = malignant. Inputs are the STANDARDIZED features (zero = the training
mean), so the natural 'reference patient' is the zero vector.

* integrated_gradients  : local attributions on the logit (log-odds of malignancy) scale. For one
                          patient they add up to  logit(patient) - logit(average patient).
* permutation_importance: how much worse the model gets (log loss up, AUC down) when a feature, or a
                          GROUP of features, is shuffled across patients. Correlated features share
                          information, so shuffling one alone understates its role; groups are
                          shuffled jointly (same row permutation) to keep within-group correlation.
* ablation_curve        : faithfulness check: replacing the features ranked most important by the
                          training mean must hurt more than replacing the same number at random.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.calibration import log_loss


def model_logit(model, X) -> np.ndarray:
    """Raw output (log-odds of malignancy) of a trained network, as a 1-D array."""
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(np.asarray(X, dtype=np.float32))).squeeze(1).numpy()


def integrated_gradients(model, X, baseline=None, steps: int = 50) -> np.ndarray:
    """Integrated gradients of the logit with respect to the inputs, shape (n_samples, n_features).

    Straight path from the baseline (default: zeros = the average patient) to each sample, midpoint
    rule with `steps` steps. Completeness: attributions of a sample sum to
    logit(sample) - logit(baseline), up to the integration error.
    """
    model.eval()
    X = torch.as_tensor(np.asarray(X, dtype=np.float32))
    base = torch.zeros_like(X) if baseline is None else torch.as_tensor(np.asarray(baseline, dtype=np.float32)).expand_as(X)
    total = torch.zeros_like(X)
    for a in (torch.arange(steps, dtype=torch.float32) + 0.5) / steps:
        point = (base + a * (X - base)).requires_grad_(True)
        (grad,) = torch.autograd.grad(model(point).sum(), point)     # samples are independent: sum is safe
        total += grad
    return ((X - base) * total / steps).detach().numpy()


def feature_groups(names, by: str = "characteristic") -> dict:
    """Group WDBC feature names (e.g. 'mean radius', 'radius error', 'worst radius').

    by='feature'        : every feature alone (30 groups of 1)
    by='characteristic' : the 10 nucleus measurements, each with its mean / error / worst version (10 groups of 3)
    by='statistic'      : mean, error and worst (3 groups of 10)
    """
    if by == "feature":
        return {n: [i] for i, n in enumerate(names)}
    groups = {}
    for i, n in enumerate(names):
        if n.startswith("mean "):
            stat, base = "mean", n[5:]
        elif n.startswith("worst "):
            stat, base = "worst", n[6:]
        elif n.endswith(" error"):
            stat, base = "error", n[:-6]
        else:
            raise ValueError(f"Unexpected feature name {n!r}: expected 'mean x', 'x error' or 'worst x'")
        groups.setdefault(base if by == "characteristic" else stat, []).append(i)
    if by not in ("characteristic", "statistic"):
        raise ValueError("by must be 'feature', 'characteristic' or 'statistic'")
    return groups


def _auc(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")


def permutation_importance(predict_proba, X, y, groups: dict, n_repeats: int = 10, seed: int = 0) -> pd.DataFrame:
    """Increase of log loss and drop of AUC when a group of columns is shuffled across samples.

    predict_proba: callable array -> P(malignant). groups: {name: [column indices]}. Each group is
    shuffled jointly, n_repeats times. Returns columns group, delta_log_loss, delta_auc (means).
    """
    X, y = np.asarray(X, dtype=np.float32), np.asarray(y)
    rng = np.random.default_rng(seed)
    p0 = predict_proba(X)
    base_ll, base_auc = log_loss(y, p0), _auc(y, p0)
    rows = []
    for name, cols in groups.items():
        d_ll, d_auc = [], []
        for _ in range(n_repeats):
            shuffled = X.copy()
            shuffled[:, cols] = X[rng.permutation(len(X))][:, cols]
            p = predict_proba(shuffled)
            d_ll.append(log_loss(y, p) - base_ll)
            d_auc.append(base_auc - _auc(y, p))
        rows.append({"group": name, "delta_log_loss": float(np.mean(d_ll)), "delta_auc": float(np.nanmean(d_auc))})
    return pd.DataFrame(rows)


def ablation_curve(predict_proba, X, y, ranking, ks, n_random: int = 20, seed: int = 0) -> pd.DataFrame:
    """Performance after replacing features by the training mean (0 after standardization).

    ranking: feature indices, most important first. For each k: 'top' replaces ranking[:k]; 'random'
    replaces k random features (averaged over n_random draws). A faithful ranking makes 'top' fall
    faster than 'random'. k = 0 is the unchanged model. Columns: kind, k, auc, accuracy, log_loss.
    """
    X, y = np.asarray(X, dtype=np.float32), np.asarray(y)
    rng = np.random.default_rng(seed)
    d = X.shape[1]

    def score(cols):
        Xa = X.copy()
        Xa[:, list(cols)] = 0.0
        p = predict_proba(Xa)
        return _auc(y, p), float(np.mean((p >= 0.5) == y)), log_loss(y, p)

    rows = []
    for k in [0, *ks]:
        a, c, l = score(ranking[:k])
        rows.append({"kind": "top", "k": k, "auc": a, "accuracy": c, "log_loss": l})
        draws = np.array([score(rng.choice(d, size=k, replace=False)) for _ in range(n_random)]) if k else np.array([score([])])
        rows.append({"kind": "random", "k": k, "auc": np.nanmean(draws[:, 0]), "accuracy": draws[:, 1].mean(), "log_loss": draws[:, 2].mean()})
    return pd.DataFrame(rows)


def shap_values(predict_fn, X, background, n_permutations: int = 30, seed: int = 0):
    """SHAP values with the model-agnostic permutation explainer (the `shap` package).

    predict_fn : callable array -> 1-D array. Use the LOGIT of the network so that values are on the
                 log-odds scale (like integrated gradients) and add up exactly:
                 sum(values[i]) + base = predict_fn(X[i])
    background : (n_bg, d) samples that define 'missing feature' (features are replaced by background
                 values). base = mean of predict_fn over the background, so the reference is the
                 AVERAGE PREDICTION, whereas integrated gradients use the prediction of the average patient.
    The estimate is exact for additive models and converges as n_permutations grows (each permutation
    contributes its forward and reversed pass).
    Returns (values with shape (n, d), base value).
    """
    try:
        import shap
    except ImportError as err:
        raise ImportError("SHAP is not installed: run  python -m pip install shap") from err

    X = np.asarray(X, dtype=np.float64)
    background = np.asarray(background, dtype=np.float64)
    d = X.shape[1]
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.explainers.Permutation(predict_fn, masker, seed=seed)
    explanation = explainer(X, max_evals=n_permutations * (2 * d + 1), silent=True)
    return np.asarray(explanation.values), float(np.mean(explanation.base_values))
