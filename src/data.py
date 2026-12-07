"""Data loading, cleaning, splitting and preprocessing.

Rules to respect:
- Drop the ID column.
- Split BEFORE scaling; fit the scaler on training data only (use a Pipeline).
- Use stratified splits and the seed from config.yaml.
"""

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import build_feature_step


def load_raw_data(config: dict) -> tuple[pd.DataFrame, pd.Series]:
    """Return features X (DataFrame) and target y (Series, 1 = malignant, 0 = benign).

    Label convention: scikit-learn encodes malignant = 0 and benign = 1, which is
    the opposite of what we want. We flip it so that the POSITIVE class is
    malignant. That way recall means "fraction of cancers we caught", and a false
    negative is a missed cancer.
    """
    source = config["data"]["source"]

    if source == "sklearn":
        bunch = load_breast_cancer(as_frame=True)
        X = bunch.data.copy()
        y = (1 - bunch.target).rename("malignant")  # flip: 1 = malignant
    elif source == "uci":
        raise NotImplementedError("UCI CSV loader not implemented yet (use source: sklearn).")
    else:
        raise ValueError(f"Unknown data source: {source!r}")

    # Safety net: never let an identifier leak in as a feature (see the paper's
    # '31 input neurons' inconsistency). Harmless for sklearn, essential for UCI.
    drop = [c for c in config["data"].get("drop_columns", []) if c in X.columns]
    X = X.drop(columns=drop)

    return X, y


def split_data(X, y, config: dict):
    """Return stratified train / validation / test splits.

    Returns (X_train, X_val, X_test, y_train, y_val, y_test).

    Sizes come from config (default 70 / 15 / 15, matching the reference paper).
    The test set is cut off FIRST and never used for any decision. The validation
    set is then taken from the remainder, so val_size is expressed as a fraction
    of the WHOLE dataset (not of the remainder).

    Stratification keeps the malignant/benign ratio the same in all three subsets,
    which matters with only ~85 samples in val/test. Row labels (the DataFrame
    index) are preserved so that overlap between subsets can be checked.
    """
    cfg = config["data"]
    test_size, val_size = cfg["test_size"], cfg["val_size"]
    if test_size <= 0 or val_size <= 0 or test_size + val_size >= 1:
        raise ValueError("test_size and val_size must be > 0 and sum to < 1.")

    seed = config["seed"]
    strat = y if cfg.get("stratify", True) else None

    # 1) hold out the test set
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=test_size, stratify=strat, random_state=seed
    )

    # 2) split the remainder into train / validation
    val_fraction = val_size / (1.0 - test_size)
    strat_rest = y_rest if cfg.get("stratify", True) else None
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_fraction, stratify=strat_rest, random_state=seed
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(config: dict) -> Pipeline:
    """Return an UNFITTED preprocessing pipeline.

    Why a Pipeline: when you call .fit(X_train, y_train), the scaler (and any feature
    selector) learns from the training data only. Calling .transform() on validation/test
    data then reuses what was learned. Inside cross-validation, wrapping preprocessing and
    model in one Pipeline makes scikit-learn refit everything on each training fold,
    which prevents leakage. Always pass y to .fit(): supervised selectors need it.

    Optional step (off by default), read from config['preprocessing']:
        feature_selection: none | corr | anova | mi | rf | rfe | pca   (see src/features.py)
        n_features:        k for anova / mi / rf / rfe / pca
        corr_threshold:    for method corr
        pca_components:    legacy shortcut for PCA after scaling (used when no method is set)
    """
    steps = [("scaler", StandardScaler())]

    feature_step = build_feature_step(config)
    if feature_step is not None:
        steps.append(feature_step)
    else:
        pca_components = (config.get("preprocessing", {}) or {}).get("pca_components")
        if pca_components is not None:
            steps.append(("pca", PCA(n_components=pca_components, random_state=config["seed"])))

    return Pipeline(steps)
