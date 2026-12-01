"""Model definitions: the paper's baseline ANN, your variants, and comparison baselines."""

from torch import nn

ACTIVATIONS = {"sigmoid": nn.Sigmoid, "relu": nn.ReLU, "tanh": nn.Tanh}


def build_ann(input_dim: int, config: dict) -> nn.Sequential:
    """Build a fully connected ANN for binary classification from config['model'].

    Architecture: input -> [Linear -> activation (-> Dropout)] x len(hidden_layers) -> Linear(1)

    The output is ONE raw logit (no sigmoid). Training uses BCEWithLogitsLoss, which
    applies the sigmoid internally in a numerically stable way; at prediction time
    we apply torch.sigmoid ourselves to get P(malignant) (see train.predict_proba).

    The paper's baseline is hidden_layers=[15], activation='sigmoid'. L2 is not part
    of the architecture: it is applied as weight decay by the optimizer (train.py).

    Call utils.set_seed(...) BEFORE this function if you want reproducible initial weights.
    """
    cfg = config["model"]
    activation = cfg["activation"]
    if activation not in ACTIVATIONS:
        raise ValueError(f"Unknown activation {activation!r}; choose from {sorted(ACTIVATIONS)}")

    layers, prev = [], input_dim
    for width in cfg["hidden_layers"]:
        layers += [nn.Linear(prev, width), ACTIVATIONS[activation]()]
        if cfg.get("dropout", 0.0) > 0:
            layers.append(nn.Dropout(cfg["dropout"]))
        prev = width
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def build_baselines(config: dict) -> dict:
    """Return tuned comparison models: logistic regression, SVM, random forest, boosting."""
    # TODO (later step)
    raise NotImplementedError
