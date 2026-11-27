"""Training loop, cross-validation and the experiment entry point."""


def train_model(model, X_train, y_train, X_val, y_val, config: dict):
    """Train with early stopping; return the fitted model and the training history."""
    # TODO
    raise NotImplementedError


def cross_validate(model_builder, X, y, config: dict) -> dict:
    """Repeated stratified k-fold CV; return per-fold metrics."""
    # TODO
    raise NotImplementedError


def run_experiment(config: dict) -> dict:
    """Full pipeline: load -> split -> preprocess -> train -> evaluate -> log."""
    # TODO
    raise NotImplementedError
