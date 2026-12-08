"""Training loop, cross-validation and the experiment entry point."""

import copy
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data import build_preprocessor
from src.explain import (ablation_curve, feature_groups, integrated_gradients, model_logit,
                         permutation_importance, shap_values)
from src.features import selected_mask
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


def _resolve_pos_weight(value, y_train):
    """Turn config['training']['pos_weight'] into a float (or None).

    None        -> unweighted loss (the paper-style baseline)
    'balanced'  -> n_benign / n_malignant of the TRAINING data (about 1.7 on WDBC)
    number > 0  -> that weight on the malignant class: a missed cancer costs `value`
                   times more than a false alarm during training
    """
    if value is None:
        return None
    if isinstance(value, str):
        if value != "balanced":
            raise ValueError(f"pos_weight must be None, 'balanced' or a positive number, got {value!r}")
        y = np.asarray(y_train)
        return float((y == 0).sum() / max((y == 1).sum(), 1))
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return float(value)
    raise ValueError(f"pos_weight must be None, 'balanced' or a positive number, got {value!r}")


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
    pos_weight = _resolve_pos_weight(t.get("pos_weight"), y_train)
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=None if pos_weight is None else torch.tensor([pos_weight], dtype=torch.float32)
    )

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
    pre = build_preprocessor(config).fit(X_arr[tr_idx], y_arr[tr_idx])   # y: supervised selectors need it
    return (
        pre.transform(X_arr[tr_idx]), y_arr[tr_idx],
        pre.transform(X_arr[va_idx]), y_arr[va_idx],
        pre.transform(X_arr[test_idx]), y_arr[test_idx],
        pre,
    )


def _fit_fold(model_builder, X, y, train_idx, test_idx, config, fold_seed):
    """Prepare one fold (no leakage), train the model, return it with val / test arrays."""
    torch.set_num_threads(1)  # tiny networks: 1 thread is fastest and avoids oversubscription
    A_tr, y_tr, A_va, y_va, A_te, y_te, _ = _prepare_fold(X, y, train_idx, test_idx, config, fold_seed)

    set_seed(fold_seed)
    model = model_builder(A_tr.shape[1], config)
    model, hist = train_model(model, A_tr, y_tr, A_va, y_va, {**config, "seed": fold_seed})
    return model, hist, (A_va, y_va), (A_te, y_te)


def _run_fold(model_builder, X, y, train_idx, test_idx, config, repeat, fold, fold_seed, threshold):
    """Train and evaluate one fold; return a flat dict of metrics."""
    model, hist, _, (A_te, y_te) = _fit_fold(model_builder, X, y, train_idx, test_idx, config, fold_seed)
    proba = predict_proba(model, A_te)
    out = compute_metrics(y_te, (proba >= threshold).astype(int), proba)
    out.update(repeat=repeat, fold=fold, epochs_run=hist["stopped_epoch"])
    return out


def _run_fold_proba(model_builder, X, y, train_idx, test_idx, config, repeat, fold, fold_seed):
    """Train one fold; return the predicted probabilities on its validation and test parts."""
    model, hist, (A_va, y_va), (A_te, y_te) = _fit_fold(model_builder, X, y, train_idx, test_idx, config, fold_seed)
    return {"repeat": repeat, "fold": fold, "epochs_run": hist["stopped_epoch"],
            "test_idx": np.asarray(test_idx), "y_test": y_te, "p_test": predict_proba(model, A_te),
            "y_val": y_va, "p_val": predict_proba(model, A_va)}


def _launch_folds(worker, model_builder, X, y, config, n_jobs, **kwargs):
    """Run `worker` on every CV fold (serially or in parallel); fold seed = config seed + fold index."""
    if n_jobs is None:
        n_jobs = config["evaluation"].get("n_jobs", 1)
    if n_jobs != 1:
        # worker processes must be able to `import src`, wherever the caller runs from
        root = str(Path(__file__).resolve().parents[1])
        os.environ["PYTHONPATH"] = root + os.pathsep + os.environ.get("PYTHONPATH", "")
    jobs = [
        delayed(worker)(model_builder, X, y, tr, te, config, rep, fold, config["seed"] + i, **kwargs)
        for i, (rep, fold, tr, te) in enumerate(_cv_splits(X, y, config))
    ]
    return Parallel(n_jobs=n_jobs)(jobs)


def cross_validate(model_builder, X, y, config: dict, n_jobs: int | None = None, threshold: float = 0.5) -> pd.DataFrame:
    """Repeated stratified k-fold CV for a PyTorch model; return one row per fold.

    model_builder(input_dim, config) -> nn.Module (for example models.build_ann).
    Folds, repeats and the inner validation fraction come from config['evaluation'].
    Per-fold seeds are config['seed'] + fold index, so results are reproducible and
    identical whether n_jobs is 1 or more.

    Columns: repeat, fold, accuracy, precision, recall, f1, specificity, roc_auc,
    tn, fp, fn, tp, epochs_run. Summarize with metrics.summarize_cv.
    """
    rows = _launch_folds(_run_fold, model_builder, X, y, config, n_jobs, threshold=threshold)
    return pd.DataFrame(rows)[
        ["repeat", "fold", "accuracy", "precision", "recall", "f1", "specificity",
         "roc_auc", "tn", "fp", "fn", "tp", "epochs_run"]
    ]


def cross_validate_proba(model_builder, X, y, config: dict, n_jobs: int | None = None) -> pd.DataFrame:
    """Same folds and training as cross_validate, but return the PREDICTED PROBABILITIES.

    One model is trained per fold; its probabilities are stored for the fold's inner
    validation set (split='val') and test set (split='test'). Any decision threshold can
    then be evaluated afterwards without retraining (see src/threshold.py). Thresholds are
    to be chosen on the 'val' rows only; the 'test' rows are for reporting.

    Columns: repeat, fold, split, row (sample position for test rows, -1 for val rows),
    y_true, proba, epochs_run.
    """
    results = _launch_folds(_run_fold_proba, model_builder, X, y, config, n_jobs)
    frames = []
    for r in results:
        for split, rows, yy, pp in (("test", r["test_idx"], r["y_test"], r["p_test"]),
                                    ("val", np.full(len(r["y_val"]), -1), r["y_val"], r["p_val"])):
            frames.append(pd.DataFrame({"repeat": r["repeat"], "fold": r["fold"], "split": split, "row": rows,
                                        "y_true": yy.astype(int), "proba": pp, "epochs_run": r["epochs_run"]}))
    return pd.concat(frames, ignore_index=True)


def _run_fold_explain(model_builder, X, y, train_idx, test_idx, config, repeat, fold, fold_seed,
                      names, group_sets, n_repeats, ig_steps, ks, n_random, lr_C, shap_perms=0, shap_background=50):
    """Train the ANN on one fold and compute every explanation on that fold's held-out samples."""
    torch.set_num_threads(1)
    A_tr, y_tr, A_va, y_va, A_te, y_te, _ = _prepare_fold(X, y, train_idx, test_idx, config, fold_seed)
    set_seed(fold_seed)
    model = model_builder(A_tr.shape[1], config)
    model, _ = train_model(model, A_tr, y_tr, A_va, y_va, {**config, "seed": fold_seed})
    pp = lambda A: predict_proba(model, A)

    perm = []
    for kind, groups in group_sets.items():                       # importance on the HELD-OUT test fold
        df = permutation_importance(pp, A_te, y_te, groups, n_repeats, seed=fold_seed)
        perm.append(df.assign(kind=kind, repeat=repeat, fold=fold))

    # ranking for the ablation test comes from the VALIDATION rows, so the faithfulness check on the
    # test fold does not reuse the data the importance was measured on
    imp_val = permutation_importance(pp, A_va, y_va, group_sets["feature"], n_repeats, seed=fold_seed)
    ranking = np.argsort(-imp_val["delta_log_loss"].to_numpy(), kind="stable")
    ablation = ablation_curve(pp, A_te, y_te, ranking, ks, n_random, seed=fold_seed).assign(repeat=repeat, fold=fold)

    lr = LogisticRegression(C=lr_C, max_iter=5000).fit(A_tr, y_tr)

    shap_out = {}
    if shap_perms:                                                   # SHAP on the logit scale, background from the training part
        rows = np.random.default_rng(fold_seed).choice(len(A_tr), size=min(shap_background, len(A_tr)), replace=False)
        values, base = shap_values(lambda A: model_logit(model, A), A_te, A_tr[rows], shap_perms, seed=fold_seed)
        shap_out = {"shap": values, "shap_base": base}
    return {**shap_out, "repeat": repeat, "fold": fold, "test_idx": np.asarray(test_idx), "y_test": y_te,
            "proba": pp(A_te), "logit": model_logit(model, A_te), "logit0": float(model_logit(model, np.zeros((1, A_te.shape[1])))[0]),
            "ig": integrated_gradients(model, A_te, steps=ig_steps), "z": A_te, "lr_coef": lr.coef_[0],
            "rank": np.argsort(ranking), "perm": pd.concat(perm, ignore_index=True), "ablation": ablation}


def explain_cross_validate(model_builder, X, y, config: dict, n_jobs: int | None = None, n_repeats: int = 10,
                           ig_steps: int = 50, ks=(1, 2, 3, 5, 10, 15), n_random: int = 20, lr_C: float = 1.0,
                           shap_permutations: int = 0, shap_background: int = 50) -> dict:
    """Train one network per CV fold and explain it on the fold's held-out samples.

    Returns a dict of DataFrames:
      perm      repeat, fold, kind ('feature' / 'characteristic' / 'statistic'), group, delta_log_loss, delta_auc
      ablation  repeat, fold, kind ('top' / 'random'), k, auc, accuracy, log_loss
      ig        one row per tested sample: repeat, fold, row, y_true, proba, logit, logit0 + one column per
                feature with its integrated-gradient attribution (log-odds scale)
      z         same layout, standardized feature values of those samples
      lr_coef   repeat, fold + one column per feature: standardized logistic-regression coefficients (reference model)
      rank      repeat, fold + one column per feature: rank of the feature in the validation-set importance
                ranking used for the ablation test (0 = most important)
      shap      (only if shap_permutations > 0) same layout as ig, with SHAP values on the log-odds scale and
                a column shap_base (expected logit over the background); sum of the features + shap_base = logit
    Validation rows (never test labels) decide the ablation ranking; IG uses no labels at all.
    """
    names = list(X.columns)
    group_sets = {by: feature_groups(names, by) for by in ("feature", "characteristic", "statistic")}
    results = _launch_folds(_run_fold_explain, model_builder, X, y, config, n_jobs, names=names, group_sets=group_sets,
                            n_repeats=n_repeats, ig_steps=ig_steps, ks=tuple(ks), n_random=n_random, lr_C=lr_C,
                            shap_perms=shap_permutations, shap_background=shap_background)

    def per_sample(key):
        frames = []
        for r in results:
            meta = pd.DataFrame({"repeat": r["repeat"], "fold": r["fold"], "row": r["test_idx"], "y_true": r["y_test"].astype(int),
                                 "proba": r["proba"], "logit": r["logit"], "logit0": r["logit0"]})
            frames.append(pd.concat([meta, pd.DataFrame(r[key], columns=names)], axis=1))
        return pd.concat(frames, ignore_index=True)

    def per_fold(key):
        return pd.DataFrame([{"repeat": r["repeat"], "fold": r["fold"], **dict(zip(names, r[key]))} for r in results])

    out = {"perm": pd.concat([r["perm"] for r in results], ignore_index=True),
           "ablation": pd.concat([r["ablation"] for r in results], ignore_index=True),
           "ig": per_sample("ig"), "z": per_sample("z"), "lr_coef": per_fold("lr_coef"), "rank": per_fold("rank")}
    if shap_permutations:
        frame = per_sample("shap")
        frame.insert(7, "shap_base", np.concatenate([np.full(len(r["test_idx"]), r["shap_base"]) for r in results]))
        out["shap"] = frame
    return out


def fold_feature_masks(X, y, config: dict) -> np.ndarray:
    """Which original features does the configured selector keep in each CV fold?

    Returns a boolean array (n_folds, n_features) using exactly the folds, inner splits and
    fitting rules of cross_validate (no network is trained, so it is fast). Rows are None-free
    only for selectors; for PCA there is nothing to return and a ValueError is raised.
    """
    masks = []
    for i, (_, _, train_idx, test_idx) in enumerate(_cv_splits(X, y, config)):
        pre = _prepare_fold(X, y, train_idx, test_idx, config, config["seed"] + i)[-1]
        mask = selected_mask(pre, np.asarray(X).shape[1])
        if mask is None:
            raise ValueError("PCA does not select original features")
        masks.append(mask)
    return np.array(masks)


def run_experiment(config: dict) -> dict:
    """Full pipeline: load -> split -> preprocess -> train -> evaluate -> log."""
    # TODO (later step)
    raise NotImplementedError
