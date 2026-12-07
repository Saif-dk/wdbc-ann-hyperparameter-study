"""Feature selection and dimensionality reduction, built to live INSIDE the preprocessing pipeline.

Every method here is fitted on the training part of a fold only (the Pipeline refits it on each
training fold), so no information from the validation / test samples reaches the selection.
Supervised methods (anova, mi, rf, rfe) use the training labels; the labels of held-out samples
are never seen.

Methods (config['preprocessing']['feature_selection']):
    none   all features (the paper's setting)
    corr   drop redundant features: repeatedly remove one of the most correlated pair while
           |r| > corr_threshold (unsupervised; the number of kept features is data-driven)
    anova  keep the k features with the highest ANOVA F-score (filter, linear)
    mi     keep the k features with the highest mutual information with the label (filter, non-linear)
    rf     keep the k features with the highest random-forest importance (embedded)
    rfe    recursive feature elimination with logistic regression down to k features (wrapper)
    pca    project the scaled features on k principal components (dimensionality reduction;
           components are mixtures of all features, so nothing is 'selected')
"""

from functools import partial

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel, SelectKBest, f_classif, mutual_info_classif
from sklearn.linear_model import LogisticRegression

SUPERVISED_K_METHODS = ("anova", "mi", "rf", "rfe")
METHODS = ("none", "corr") + SUPERVISED_K_METHODS + ("pca",)


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop redundant features: while some pair has |correlation| > threshold, remove from the
    most correlated pair the feature with the larger mean |correlation| to the remaining features.

    Deterministic; uses only the data given to fit (the training part of a fold).
    """

    def __init__(self, threshold: float = 0.9):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        corr = np.nan_to_num(np.abs(np.corrcoef(X, rowvar=False)))
        keep = np.ones(X.shape[1], dtype=bool)
        while True:
            idx = np.where(keep)[0]
            if len(idx) < 2:
                break
            sub = corr[np.ix_(idx, idx)].copy()
            np.fill_diagonal(sub, 0.0)
            if sub.max() <= self.threshold:
                break
            i, j = np.unravel_index(np.argmax(sub), sub.shape)
            drop = idx[i] if sub[i].sum() >= sub[j].sum() else idx[j]
            keep[drop] = False
        self.support_ = keep
        return self

    def get_support(self):
        return self.support_.copy()

    def transform(self, X):
        return np.asarray(X)[:, self.support_]


def build_feature_step(config: dict):
    """Return (step_name, transformer) for config['preprocessing'], or None for 'none'."""
    p = config.get("preprocessing", {}) or {}
    method = p.get("feature_selection") or "none"
    if method not in METHODS:
        raise ValueError(f"Unknown feature_selection {method!r}; choose from {METHODS}")
    if method == "none":
        return None
    seed = config["seed"]
    if method == "corr":
        return "select", CorrelationFilter(p.get("corr_threshold", 0.9))

    k = p.get("n_features")
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError(f"feature_selection '{method}' needs preprocessing.n_features (an integer >= 1)")
    if method == "pca":
        return "pca", PCA(n_components=k, random_state=seed)
    if method == "anova":
        return "select", SelectKBest(f_classif, k=k)
    if method == "mi":
        return "select", SelectKBest(partial(mutual_info_classif, random_state=seed), k=k)
    if method == "rf":
        forest = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
        return "select", SelectFromModel(forest, max_features=k, threshold=-np.inf)   # top-k by importance
    return "select", RFE(LogisticRegression(max_iter=1000), n_features_to_select=k, step=1)   # rfe


def selected_mask(pipeline, n_features: int):
    """Boolean mask of the original features kept by a FITTED preprocessing pipeline.

    All True when nothing is selected; None for PCA (components are not original features).
    """
    if "pca" in pipeline.named_steps:
        return None
    if "select" in pipeline.named_steps:
        return np.asarray(pipeline.named_steps["select"].get_support(), dtype=bool)
    return np.ones(n_features, dtype=bool)
