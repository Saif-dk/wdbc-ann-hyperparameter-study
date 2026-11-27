"""Model definitions: the paper's baseline ANN, your variants, and comparison baselines."""


def build_ann(input_dim: int, config: dict):
    """Build the ANN from config (hidden layers, activation, dropout, L2)."""
    # TODO
    raise NotImplementedError


def build_baselines(config: dict) -> dict:
    """Return tuned comparison models: logistic regression, SVM, random forest, boosting."""
    # TODO
    raise NotImplementedError
