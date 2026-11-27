"""Data loading, cleaning, splitting and preprocessing.

Rules to respect:
- Drop the ID column.
- Split BEFORE scaling; fit the scaler on training data only (use a Pipeline).
- Use stratified splits and the seed from config.yaml.
"""


def load_raw_data(config: dict):
    """Return features X and target y (encoded 0/1) from the chosen source."""
    # TODO
    raise NotImplementedError


def split_data(X, y, config: dict):
    """Return stratified train / validation / test splits."""
    # TODO
    raise NotImplementedError


def build_preprocessor(config: dict):
    """Return a preprocessing object (e.g. scaler, optional feature selection)."""
    # TODO
    raise NotImplementedError
