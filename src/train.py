"""Training loop, cross-validation and the experiment entry point."""

import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def _to_tensor(a) -> torch.Tensor:
    """Convert a DataFrame / Series / array to a float32 tensor."""
    return torch.as_tensor(np.asarray(a, dtype=np.float32))


def predict_proba(model: nn.Module, X) -> np.ndarray:
    """Return P(malignant) for each row of X as a 1-D numpy array in [0, 1].

    X must already be preprocessed (scaled) with the SAME fitted preprocessor used
    for training.
    """
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(_to_tensor(X))).squeeze(1).numpy()


def _loss_and_accuracy(model, X, y, loss_fn):
    model.eval()
    with torch.no_grad():
        logits = model(X)
        return loss_fn(logits, y).item(), ((logits > 0).float() == y).float().mean().item()


def train_model(model, X_train, y_train, X_val, y_val, config: dict):
    """Train with mini-batches and early stopping on the validation loss.

    Inputs must be ALREADY scaled arrays. Returns (model, history), where the model
    has been restored to its best epoch (lowest validation loss) and history is a
    dict with lists: train_loss, val_loss, val_accuracy, plus best_epoch (0-based)
    and stopped_epoch (number of epochs actually run).

    Reproducibility: batch shuffling uses a torch.Generator seeded from config['seed'].
    The validation set is the only thing used to decide when to stop; the test set
    is never touched here.
    """
    t = config["training"]
    seed = config["seed"]

    Xtr, ytr = _to_tensor(X_train), _to_tensor(y_train).unsqueeze(1)
    Xva, yva = _to_tensor(X_val), _to_tensor(y_val).unsqueeze(1)

    optimizers = {"adam": torch.optim.Adam, "sgd": torch.optim.SGD}
    if t["optimizer"] not in optimizers:
        raise ValueError(f"Unknown optimizer {t['optimizer']!r}; choose from {sorted(optimizers)}")
    optimizer = optimizers[t["optimizer"]](
        model.parameters(), lr=t["learning_rate"], weight_decay=config["model"].get("l2", 0.0)
    )
    loss_fn = nn.BCEWithLogitsLoss()

    loader = DataLoader(
        TensorDataset(Xtr, ytr),
        batch_size=t["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )

    history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_val, best_state, best_epoch, wait = float("inf"), copy.deepcopy(model.state_dict()), 0, 0

    for epoch in range(t["max_epochs"]):
        model.train()
        running = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * len(xb)

        val_loss, val_acc = _loss_and_accuracy(model, Xva, yva, loss_fn)
        history["train_loss"].append(running / len(Xtr))
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_acc)

        if val_loss < best_val:
            best_val, best_state, best_epoch, wait = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= t["early_stopping_patience"]:
                break

    model.load_state_dict(best_state)  # restore the best epoch, not the last one
    history["best_epoch"] = best_epoch
    history["stopped_epoch"] = len(history["val_loss"])
    return model, history


def cross_validate(model_builder, X, y, config: dict) -> dict:
    """Repeated stratified k-fold CV; return per-fold metrics."""
    # TODO (Step 6)
    raise NotImplementedError


def run_experiment(config: dict) -> dict:
    """Full pipeline: load -> split -> preprocess -> train -> evaluate -> log."""
    # TODO (Step 6)
    raise NotImplementedError
