"""Data loading, cleaning, splitting and preprocessing.

Rules to respect:
- Drop the ID column.
- Split BEFORE scaling; fit the scaler on training data only (use a Pipeline).
- Use stratified splits and the seed from config.yaml.
"""

import pandas as pd
from sklearn.datasets import load_breast_cancer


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
    """Return stratified train / validation / test splits."""
    # TODO (Step 2)
    raise NotImplementedError


def build_preprocessor(config: dict):
    """Return a preprocessing object (e.g. scaler, optional feature selection)."""
    # TODO (Step 2)
    raise NotImplementedError
