"""Nested cross-validation and the pre-declared model-selection rule.

Why nested: choosing hyperparameters (or a model) with the same folds that report the score makes the
score optimistic (we measured 0.07 to 0.21 points in Step 7). Here, for every OUTER fold each
candidate tunes its hyperparameters ONLY on that fold's training part (INNER cross-validation), is
refitted on the whole training part with the winning parameters, and is scored once on the outer test
fold. The outer scores are therefore free of selection bias and can be compared fairly.

Candidates (config['nested']['candidates']):
    logreg     logistic regression, C tuned on a grid
    svm        RBF SVM, C and gamma tuned on a grid
    ann_paper  the paper-style ANN, NOT tuned (no selection, no bias)
    ann_tuned  the ANN choosing among a small fixed set of configurations (the paper-style one is in it)

The selection rule (apply_selection_rule) is written in config.yaml BEFORE any result exists.
"""

import itertools
import json
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.baselines import make_estimator
from src.calibration import calibration_by_fold
from src.data import build_preprocessor
from src.metrics import statistical_comparison
from src.models import build_ann
from src.threshold import evaluate_thresholds
from src.train import _launch_folds, predict_proba, train_model
from src.tuning import apply_params
from src.utils import set_seed


# ----------------------------------------------------------------------------------
# Candidates
# ----------------------------------------------------------------------------------

def ann_search_configs(config: dict) -> list:
    """The configurations the tuned ANN chooses from: the paper-style one plus (budget - 1) seeded random
    alternatives from the Step 7 search space. Fixed for all outer folds, so it is a design choice, not noise."""
    space = config["tuning"]["experiment_a"]["search_space"]
    baseline = {"hidden_width": config["model"]["hidden_layers"][0], "learning_rate": config["training"]["learning_rate"],
                "activation": config["model"]["activation"], "max_epochs": config["training"]["max_epochs"]}
    names = list(space)
    allcfg = [dict(zip(names, combo)) for combo in itertools.product(*(space[n] for n in names))]
    others = [c for c in allcfg if c != baseline]
    order = np.random.default_rng(config["seed"]).permutation(len(others))
    budget = config["nested"]["ann_search_budget"]
    return [baseline] + [others[i] for i in order[: max(budget - 1, 0)]]


def build_candidate_specs(config: dict) -> dict:
    """{candidate: {'kind', 'name', 'configs', 'inner_folds'}} for the candidates listed in config['nested']."""
    nested, blocks = config["nested"], config["baselines"]["models"]
    specs = {}
    for cand in nested["candidates"]:
        if cand in ("logreg", "svm"):
            space = blocks[cand]["search_space"]
            names = list(space)
            configs = [dict(zip(names, combo)) for combo in itertools.product(*(space[n] for n in names))]
            specs[cand] = {"kind": "sk", "name": cand, "configs": configs, "inner_folds": nested["inner_folds"]}
        elif cand == "ann_paper":
            specs[cand] = {"kind": "ann", "name": cand, "configs": [{}], "inner_folds": nested["ann_inner_folds"]}
        elif cand == "ann_tuned":
            specs[cand] = {"kind": "ann", "name": cand, "configs": ann_search_configs(config), "inner_folds": nested["ann_inner_folds"]}
        else:
            raise ValueError(f"Unknown candidate {cand!r}")
    return specs


# ----------------------------------------------------------------------------------
# Fitting helpers (everything is fitted on the training samples it is given, nothing else)
# ----------------------------------------------------------------------------------

def _ann_fit_predict(params, X_tr, y_tr, X_te, config, seed):
    """Paper-style training procedure (inner validation split for early stopping, scaler on the training part)."""
    cfg = apply_params(config, params)
    frac = cfg["evaluation"].get("inner_val_fraction", 0.15)
    pos = np.arange(len(X_tr))
    tr, va = train_test_split(pos, test_size=frac, stratify=y_tr, random_state=seed)
    pre = build_preprocessor(cfg).fit(X_tr[tr], y_tr[tr])
    A_tr, A_va, A_te = pre.transform(X_tr[tr]), pre.transform(X_tr[va]), pre.transform(X_te)
    set_seed(seed)
    model, _ = train_model(build_ann(A_tr.shape[1], cfg), A_tr, y_tr[tr], A_va, y_tr[va], {**cfg, "seed": seed})
    return predict_proba(model, A_te)


def _sk_fit_predict(name, params, X_tr, y_tr, X_te, config, seed):
    pre = build_preprocessor(config).fit(X_tr, y_tr)
    est = make_estimator(name, params, seed).fit(pre.transform(X_tr), y_tr)
    return est.predict_proba(pre.transform(X_te))[:, 1]


def _fit_predict(spec, params, X_tr, y_tr, X_te, config, seed):
    if spec["kind"] == "ann":
        return _ann_fit_predict(params, X_tr, y_tr, X_te, config, seed)
    return _sk_fit_predict(spec["name"], params, X_tr, y_tr, X_te, config, seed)


def _inner_scores(spec, X_tr, y_tr, config, seed) -> list:
    """Mean inner-CV accuracy of every configuration of a candidate, on the OUTER TRAINING part only."""
    skf = StratifiedKFold(n_splits=spec["inner_folds"], shuffle=True, random_state=seed)
    splits = list(skf.split(X_tr, y_tr))
    scores = []
    for params in spec["configs"]:
        accs = []
        for j, (a, b) in enumerate(splits):
            p = _fit_predict(spec, params, X_tr[a], y_tr[a], X_tr[b], config, seed + 1000 * (j + 1))
            accs.append(float(np.mean((p >= 0.5) == y_tr[b])))
        scores.append(float(np.mean(accs)))
    return scores


def _nested_outer_fold(specs, X, y, train_idx, test_idx, config, repeat, fold, fold_seed):
    """One outer fold: every candidate tunes on the training part, refits, predicts the outer test part."""
    X_arr, y_arr = np.asarray(X, dtype=np.float32), np.asarray(y)
    X_tr, y_tr, X_te, y_te = X_arr[train_idx], y_arr[train_idx], X_arr[test_idx], y_arr[test_idx]
    results = {}
    for cand, spec in specs.items():
        start = time.perf_counter()
        if len(spec["configs"]) > 1:
            scores = _inner_scores(spec, X_tr, y_tr, config, fold_seed)
            best = int(np.argmax(scores))                              # first best on ties: deterministic
            params, inner = spec["configs"][best], scores[best]
        else:
            params, inner = spec["configs"][0], float("nan")           # nothing to tune
        proba = _fit_predict(spec, params, X_tr, y_tr, X_te, config, fold_seed)
        results[cand] = {"proba": proba, "params": params, "inner_score": inner, "seconds": time.perf_counter() - start}
    return {"repeat": repeat, "fold": fold, "test_idx": np.asarray(test_idx), "y_test": y_te, "results": results}


def nested_cross_validate(config: dict, X, y, n_jobs=None) -> dict:
    """Nested CV of all candidates on the outer folds of config['evaluation'] (same folds as every earlier step).

    Returns {'preds': predictions table (repeat, fold, split='test', row, y_true, proba, candidate),
             'chosen': hyperparameters chosen in each outer fold (repeat, fold, candidate, params, inner_score, seconds)}.
    """
    specs = build_candidate_specs(config)
    outs = _launch_folds(_nested_outer_fold, specs, X, y, config, n_jobs)
    preds, chosen = [], []
    for o in outs:
        for cand, r in o["results"].items():
            preds.append(pd.DataFrame({"repeat": o["repeat"], "fold": o["fold"], "split": "test", "row": o["test_idx"],
                                       "y_true": o["y_test"].astype(int), "proba": r["proba"], "candidate": cand}))
            chosen.append({"repeat": o["repeat"], "fold": o["fold"], "candidate": cand, "params": json.dumps(r["params"], sort_keys=True),
                           "inner_score": r["inner_score"], "seconds": r["seconds"]})
    return {"preds": pd.concat(preds, ignore_index=True), "chosen": pd.DataFrame(chosen)}


# ----------------------------------------------------------------------------------
# Per-fold metrics and the pre-declared selection rule
# ----------------------------------------------------------------------------------

def outer_fold_metrics(preds: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Per-fold test metrics of every candidate at one threshold, plus Brier score and log loss."""
    frames = []
    for cand, sub in preds.groupby("candidate"):
        sub = sub.drop(columns="candidate")
        m = evaluate_thresholds(sub, [threshold]).drop(columns="threshold")
        c = calibration_by_fold(sub)
        frames.append(m.merge(c, on=["repeat", "fold"]).assign(candidate=cand))
    return pd.concat(frames, ignore_index=True)


def apply_selection_rule(per_fold: pd.DataFrame, config: dict) -> dict:
    """Apply the selection rule declared in config['nested'] to the outer-fold results.

    1. best = candidate with the highest mean outer-fold accuracy.
    2. A candidate is TIED on accuracy unless it is significantly WORSE than best (paired Wilcoxon on the
       same folds, Bonferroni over the number of comparisons, mean difference < 0).
    3. recall guard (if enabled): it must also not be significantly worse than the best-recall candidate.
    4. Among the eligible candidates choose: lowest simplicity tier, then lowest mean Brier score, then
       lowest mean number of missed cancers.
    Returns {'table': DataFrame, 'chosen': name, 'steps': [explanation lines]}.
    """
    nested = config["nested"]
    sel, alpha, tiers = nested["selection"], nested["alpha"], nested["simplicity"]
    cands = sorted(per_fold["candidate"].unique())
    wide = {col: per_fold.pivot_table(index=["repeat", "fold"], columns="candidate", values=col) for col in ("accuracy", "recall", "brier", "fn")}
    a_corr = alpha / max(len(cands) - 1, 1)
    best_acc, best_rec = wide["accuracy"].mean().idxmax(), wide["recall"].mean().idxmax()

    def worse_than(col, c, best):
        if c == best:
            return False, float("nan")
        t = statistical_comparison(wide[col][c].to_numpy(), wide[col][best].to_numpy(), alpha=a_corr)
        return bool(t["p_value"] < a_corr and t["mean_diff"] < 0), t["p_value"]

    rows = []
    for c in cands:
        w_acc, p_acc = worse_than("accuracy", c, best_acc)
        w_rec, p_rec = worse_than("recall", c, best_rec)
        tied = not w_acc
        guard = (not sel["recall_guard"]) or (not w_rec)
        rows.append({"candidate": c, "accuracy": wide["accuracy"][c].mean(), "recall": wide["recall"][c].mean(),
                     "brier": wide["brier"][c].mean(), "missed cancers/fold": wide["fn"][c].mean(),
                     "p (accuracy vs best)": p_acc, "tied on accuracy": tied, "p (recall vs best recall)": p_rec,
                     "passes recall guard": guard, "eligible": tied and guard, "simplicity tier": tiers[c]})
    table = pd.DataFrame(rows).set_index("candidate")
    eligible = table[table["eligible"]]
    chosen = eligible.sort_values(["simplicity tier", "brier", "missed cancers/fold"]).index[0]

    steps = [f"Best mean accuracy: {best_acc} ({table.loc[best_acc, 'accuracy']:.4f}); best mean recall: {best_rec} ({table.loc[best_rec, 'recall']:.4f}).",
             f"Significance threshold per comparison: {a_corr:.4f} (alpha {alpha} / {max(len(cands) - 1, 1)}).",
             f"Tied on accuracy with {best_acc}: {', '.join(table.index[table['tied on accuracy']])}.",
             (f"Passing the recall guard: {', '.join(table.index[table['passes recall guard']])}." if sel["recall_guard"] else "Recall guard disabled."),
             f"Eligible: {', '.join(eligible.index)}.",
             f"Tie-breakers (simplicity tier, then Brier score, then missed cancers) select: {chosen}."]
    return {"table": table, "chosen": chosen, "steps": steps}
