"""Training loop, cross-validation and the experiment entry point."""

import copy
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import build_preprocessor
from src.metrics import compute_metrics
from src.utils import set_seed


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


def _cv_splits(X, y, config: dict):
    """Yield (repeat, fold, train_idx, test_idx) for repeated stratified k-fold.

    The splitter is seeded from config['seed'], so every model compared with the
    same config sees EXACTLY the same folds. That is what makes paired tests valid.
    Indices are positional (0..n-1), not DataFrame labels.
    """
    ev = config["evaluation"]
    k = ev["cv_folds"]
    rskf = RepeatedStratifiedKFold(n_splits=k, n_repeats=ev["cv_repeats"], random_state=config["seed"])
    for i, (train_idx, test_idx) in enumerate(rskf.split(X, y)):
        yield i // k, i % k, train_idx, test_idx


def _prepare_fold(X, y, train_idx, test_idx, config: dict, fold_seed: int):
    """Build the arrays for one fold with NO leakage.

    1. The fold's test part is set aside and never used for any decision.
    2. The remaining training part is split (stratified) into inner-train and an
       inner-validation set, used only for early stopping.
    3. The scaler is fitted on inner-train ONLY, then applied to the other two.
    """
    X_arr, y_arr = np.asarray(X, dtype=np.float32), np.asarray(y)
    frac = config["evaluation"].get("inner_val_fraction", 0.15)

    tr_idx, va_idx = train_test_split(
        train_idx, test_size=frac, stratify=y_arr[train_idx], random_state=fold_seed
    )
    pre = build_preprocessor(config).fit(X_arr[tr_idx])
    return (
        pre.transform(X_arr[tr_idx]), y_arr[tr_idx],
        pre.transform(X_arr[va_idx]), y_arr[va_idx],
        pre.transform(X_arr[test_idx]), y_arr[test_idx],
        pre,
    )


def _run_fold(model_builder, X, y, train_idx, test_idx, config, repeat, fold, fold_seed, threshold):
    """Train and evaluate one fold; return a flat dict of metrics."""
    torch.set_num_threads(1)  # tiny networks: 1 thread is fastest and avoids oversubscription
    A_tr, y_tr, A_va, y_va, A_te, y_te, _ = _prepare_fold(X, y, train_idx, test_idx, config, fold_seed)

    set_seed(fold_seed)
    model = model_builder(A_tr.shape[1], config)
    model, hist = train_model(model, A_tr, y_tr, A_va, y_va, {**config, "seed": fold_seed})

    proba = predict_proba(model, A_te)
    out = compute_metrics(y_te, (proba >= threshold).astype(int), proba)
    out.update(repeat=repeat, fold=fold, epochs_run=hist["stopped_epoch"])
    return out


def cross_validate(model_builder, X, y, config: dict, n_jobs: int | None = None, threshold: float = 0.5) -> pd.DataFrame:
    """Repeated stratified k-fold CV for a PyTorch model; return one row per fold.

    model_builder(input_dim, config) -> nn.Module (for example models.build_ann).
    Folds, repeats and the inner validation fraction come from config['evaluation'].
    Per-fold seeds are config['seed'] + fold index, so results are reproducible and
    identical whether n_jobs is 1 or more.

    Columns: repeat, fold, accuracy, precision, recall, f1, specificity, roc_auc,
    tn, fp, fn, tp, epochs_run. Summarize with metrics.summarize_cv.
    """
    if n_jobs is None:
        n_jobs = config["evaluation"].get("n_jobs", 1)
    if n_jobs != 1:
        # worker processes must be able to `import src`, wherever the caller runs from
        root = str(Path(__file__).resolve().parents[1])
        os.environ["PYTHONPATH"] = root + os.pathsep + os.environ.get("PYTHONPATH", "")

    jobs = [
        delayed(_run_fold)(model_builder, X, y, tr, te, config, rep, fold, config["seed"] + i, threshold)
        for i, (rep, fold, tr, te) in enumerate(_cv_splits(X, y, config))
    ]
    rows = Parallel(n_jobs=n_jobs)(jobs)
    return pd.DataFrame(rows)[
        ["repeat", "fold", "accuracy", "precision", "recall", "f1", "specificity",
         "roc_auc", "tn", "fp", "fn", "tp", "epochs_run"]
    ]


def run_experiment(config: dict) -> dict:
    """Full pipeline: load -> split -> preprocess -> train -> evaluate -> log."""
    # TODO (later step)
    raise NotImplementedError
