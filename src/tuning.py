"""Hyperparameter search strategies to compare.

1. Taguchi: orthogonal array over several factors + signal-to-noise analysis
2. Grid search (exhaustive: also the ground truth when the space is small enough)
3. Random search
4. Bayesian optimization (Optuna, TPE sampler)

Common contract
---------------
search_space : dict {factor_name: [level1, level2, ...]}   (discrete levels)
objective    : callable params -> dict with at least 'score' (float, larger is better),
               'fold_scores' (array) and 'seconds' (float). Use TrialEvaluator.

Every search function returns a dict with
    method, trials (DataFrame, one row per trial, in order), best_params, best_score,
    n_trials, n_unique, total_seconds
(Taguchi adds oa, main_effects, contribution, predicted_params, predicted_score).

Fairness: all methods are scored by the SAME evaluator (same folds, same seeds), and
the selected configuration of every method is its best OBSERVED trial. Cost is counted
as the number of distinct configurations evaluated and their summed wall time.
"""

import copy
import itertools
import time

import numpy as np
import pandas as pd

from src.models import build_ann
from src.train import cross_validate

# ----------------------------------------------------------------------------------
# Applying a parameter dict to a config
# ----------------------------------------------------------------------------------

_PARAM_TO_CONFIG = {
    "activation": ("model", "activation"),
    "dropout": ("model", "dropout"),
    "l2": ("model", "l2"),
    "learning_rate": ("training", "learning_rate"),
    "max_epochs": ("training", "max_epochs"),
    "batch_size": ("training", "batch_size"),
    "optimizer": ("training", "optimizer"),
}


def apply_params(base_config: dict, params: dict) -> dict:
    """Return a COPY of base_config with the tuning parameters applied.

    Special factors: hidden_width and n_layers together build model.hidden_layers
    (n_layers layers of hidden_width neurons each). Missing ones keep the base value.
    """
    cfg = copy.deepcopy(base_config)
    p = dict(params)

    width, n_layers = p.pop("hidden_width", None), p.pop("n_layers", None)
    if width is not None or n_layers is not None:
        base_layers = cfg["model"]["hidden_layers"]
        width = int(width) if width is not None else base_layers[0]
        n_layers = int(n_layers) if n_layers is not None else len(base_layers)
        cfg["model"]["hidden_layers"] = [width] * n_layers

    for key, value in p.items():
        if key not in _PARAM_TO_CONFIG:
            raise ValueError(f"Unknown tuning factor {key!r}; known: {sorted(_PARAM_TO_CONFIG)}")
        section, name = _PARAM_TO_CONFIG[key]
        cfg[section][name] = value
    return cfg


def search_space_size(search_space: dict) -> int:
    """Number of configurations in the full factorial grid."""
    return int(np.prod([len(v) for v in search_space.values()]))


# ----------------------------------------------------------------------------------
# Evaluator: one place that scores a configuration (with caching)
# ----------------------------------------------------------------------------------

class TrialEvaluator:
    """Score a parameter dict by repeated stratified CV (default 5 folds x 2 repeats).

    Results are cached by parameter values. Because training is fully seeded, a
    configuration always gives the same result, so a cache hit is exactly what a fresh
    run would produce. The ORIGINAL wall time of each configuration is stored and
    reported on every hit, so each search method is charged the real cost of every
    distinct configuration it asks for, even when another method computed it first.
    """

    METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "fn", "fp")

    def __init__(self, X, y, base_config: dict, metric: str = "accuracy",
                 cv_folds: int = 5, cv_repeats: int = 2, n_jobs=None):
        self.X, self.y, self.base_config = X, y, base_config
        self.metric, self.cv_folds, self.cv_repeats, self.n_jobs = metric, cv_folds, cv_repeats, n_jobs
        self.cache: dict = {}
        self.n_computed = 0

    @staticmethod
    def _key(params: dict):
        return tuple(sorted(params.items()))

    def __call__(self, params: dict) -> dict:
        key = self._key(params)
        if key in self.cache:
            return self.cache[key]

        cfg = apply_params(self.base_config, params)
        cfg["evaluation"].update(cv_folds=self.cv_folds, cv_repeats=self.cv_repeats)
        start = time.perf_counter()
        folds = cross_validate(build_ann, self.X, self.y, cfg, n_jobs=self.n_jobs)
        seconds = time.perf_counter() - start

        result = {
            "score": float(folds[self.metric].mean()),
            "fold_scores": folds[self.metric].to_numpy(dtype=float),
            "seconds": seconds,
            "metrics": {m: float(folds[m].mean()) for m in self.METRICS if m in folds},
        }
        self.cache[key] = result
        self.n_computed += 1
        return result


# ----------------------------------------------------------------------------------
# Shared bookkeeping
# ----------------------------------------------------------------------------------

def _finish(method: str, search_space: dict, records: list, **extra) -> dict:
    """Turn a list of trial records into the standard result dict."""
    trials = pd.DataFrame(records)
    trials.insert(0, "trial", np.arange(1, len(trials) + 1))
    trials["best_so_far"] = trials["score"].cummax()
    factors = list(search_space)
    best = trials.loc[trials["score"].idxmax()]          # first best (earliest) on ties
    unique = trials.drop_duplicates(subset=factors)
    return {
        "method": method,
        "trials": trials,
        "best_params": {f: _py(best[f]) for f in factors},
        "best_score": float(best["score"]),
        "n_trials": len(trials),
        "n_unique": len(unique),
        "total_seconds": float(unique["seconds"].sum()),
        **extra,
    }


def _py(v):
    """numpy scalar -> plain Python value (keeps configs YAML/JSON friendly)."""
    return v.item() if hasattr(v, "item") else v


def _record(params: dict, result: dict, phase: str) -> dict:
    return {"phase": phase, **params, "score": result["score"], "seconds": result["seconds"]}


def _same_value(a, b) -> bool:
    """Equality that treats 3 and 3.0 as equal (but 'sqrt' only equal to 'sqrt')."""
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    try:
        return bool(np.isclose(float(a), float(b)))
    except (TypeError, ValueError):
        return a == b


def matching_trials(trials: pd.DataFrame, params: dict) -> pd.Series:
    """Boolean mask of the rows of a trials table that have exactly these parameter values.

    Safer than comparing strings: a parameter dict mixing ints and floats is silently
    turned into floats by pandas ('3' vs '3.0'), which makes naive comparisons miss.
    """
    mask = np.ones(len(trials), dtype=bool)
    for factor, value in params.items():
        mask &= trials[factor].map(lambda a: _same_value(a, value)).to_numpy(dtype=bool)
    return pd.Series(mask, index=trials.index)


def best_params_from_csv(path: str, factors: list) -> dict:
    """Best configuration of a saved trials table (first row with the highest score), with clean types.

    CSV round trips turn mixed columns into text ('0.001' next to 'scale'): numbers are converted
    back to int / float and real words stay strings.
    """
    trials = pd.read_csv(path)
    row = trials.loc[trials["score"].idxmax()]
    params = {}
    for f in factors:
        v = row[f]
        if hasattr(v, "item"):
            v = v.item()
        if isinstance(v, str):
            for cast in (int, float):
                try:
                    v = cast(v)
                    break
                except ValueError:
                    continue
        params[f] = v
    return params


def best_of_first(trials: pd.DataFrame, k: int, factors: list) -> tuple:
    """Best observed (params, score) among the first k trials of a search."""
    head = trials.head(k)
    row = head.loc[head["score"].idxmax()]
    return {f: _py(row[f]) for f in factors}, float(row["score"])


# ----------------------------------------------------------------------------------
# Grid search
# ----------------------------------------------------------------------------------

def grid_search(search_space: dict, objective) -> dict:
    """Exhaustive search over every combination (the ground truth for small spaces)."""
    names = list(search_space)
    records = []
    for combo in itertools.product(*(search_space[n] for n in names)):
        params = dict(zip(names, combo))
        records.append(_record(params, objective(params), "grid"))
    return _finish("grid", search_space, records)


# ----------------------------------------------------------------------------------
# Random search
# ----------------------------------------------------------------------------------

def _decode(index: int, search_space: dict) -> dict:
    """Map an integer 0..size-1 to one configuration (mixed-radix decoding)."""
    params = {}
    for name, levels in reversed(list(search_space.items())):
        index, r = divmod(index, len(levels))
        params[name] = levels[r]
    return dict(reversed(list(params.items())))


def random_search(search_space: dict, objective, n_trials: int, seed: int = 0) -> dict:
    """Evaluate n_trials DISTINCT configurations drawn uniformly at random.

    Sampling is without replacement. For a given seed, a run with fewer trials is exactly
    the beginning of a longer run, so one long run per seed also gives every smaller budget.
    """
    size = search_space_size(search_space)
    # one random ordering of the whole space, truncated: the first k configurations of a
    # seed are therefore IDENTICAL for every budget k (prefix property, used for budgets)
    chosen = np.random.default_rng(seed).permutation(size)[:n_trials]
    records = []
    for idx in chosen:
        params = _decode(int(idx), search_space)
        records.append(_record(params, objective(params), "random"))
    return _finish("random", search_space, records)


# ----------------------------------------------------------------------------------
# Bayesian optimization (Optuna / TPE)
# ----------------------------------------------------------------------------------

def optuna_search(search_space: dict, objective, n_trials: int, seed: int = 0, n_startup: int = 5) -> dict:
    """Optuna with the TPE sampler. The first n_startup trials are random, the rest guided.

    n_startup is fixed (not tied to n_trials), so the first k trials of a long run
    equal a k-trial run with the same seed.
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    records = []

    def _objective(trial):
        params = {name: trial.suggest_categorical(name, list(levels)) for name, levels in search_space.items()}
        result = objective(params)
        records.append(_record(params, result, "optuna"))
        return result["score"]

    sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(_objective, n_trials=n_trials)
    return _finish("optuna", search_space, records)


# ----------------------------------------------------------------------------------
# Taguchi method
# ----------------------------------------------------------------------------------

# Standard orthogonal arrays (levels numbered from 1 in the literature; stored from 0).
_L9 = np.array([
    [1, 1, 1, 1], [1, 2, 2, 2], [1, 3, 3, 3],
    [2, 1, 2, 3], [2, 2, 3, 1], [2, 3, 1, 2],
    [3, 1, 3, 2], [3, 2, 1, 3], [3, 3, 2, 1],
]) - 1

_L18 = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 2, 2, 2, 2, 2, 2], [1, 1, 3, 3, 3, 3, 3, 3],
    [1, 2, 1, 1, 2, 2, 3, 3], [1, 2, 2, 2, 3, 3, 1, 1], [1, 2, 3, 3, 1, 1, 2, 2],
    [1, 3, 1, 2, 1, 3, 2, 3], [1, 3, 2, 3, 2, 1, 3, 1], [1, 3, 3, 1, 3, 2, 1, 2],
    [2, 1, 1, 3, 3, 2, 2, 1], [2, 1, 2, 1, 1, 3, 3, 2], [2, 1, 3, 2, 2, 1, 1, 3],
    [2, 2, 1, 2, 3, 1, 3, 2], [2, 2, 2, 3, 1, 2, 1, 3], [2, 2, 3, 1, 2, 3, 2, 1],
    [2, 3, 1, 3, 2, 3, 1, 2], [2, 3, 2, 1, 3, 1, 2, 3], [2, 3, 3, 2, 1, 2, 3, 1],
]) - 1

# column level-counts of each array
_OA = {"L9": (_L9, [3, 3, 3, 3]), "L18": (_L18, [2, 3, 3, 3, 3, 3, 3, 3])}


def orthogonal_array(name: str) -> np.ndarray:
    """Return a standard orthogonal array (rows = runs, columns = factors, levels from 0)."""
    return _OA[name][0].copy()


def choose_orthogonal_array(search_space: dict) -> tuple:
    """Pick the smallest standard array that fits; return (name, {factor: column}).

    L9 : up to four 3-level factors (9 runs).
    L18: up to one 2-level factor and up to seven 3-level factors (18 runs).
    """
    n2 = [f for f, v in search_space.items() if len(v) == 2]
    n3 = [f for f, v in search_space.items() if len(v) == 3]
    if len(n2) + len(n3) != len(search_space):
        raise ValueError("Taguchi arrays here support only 2- and 3-level factors.")
    if not n2 and len(n3) <= 4:
        return "L9", {f: i for i, f in enumerate(n3)}
    if len(n2) <= 1 and len(n3) <= 7:
        columns = {f: 0 for f in n2}
        columns.update({f: 1 + i for i, f in enumerate(n3)})
        return "L18", columns
    raise ValueError("Search space too large for L9 / L18 (max: 4 three-level factors, "
                     "or 1 two-level + 7 three-level factors).")


def signal_to_noise_larger_is_better(scores) -> float:
    """Taguchi S/N ratio for 'larger is better': -10 * log10(mean(1 / y^2)).

    Computed over the fold scores of one configuration, so it rewards a high mean AND
    penalizes variability across folds (the 'robustness' idea of the Taguchi method).
    """
    y = np.clip(np.asarray(scores, dtype=float), 1e-9, None)
    return float(-10.0 * np.log10(np.mean(1.0 / y ** 2)))


def taguchi_search(search_space: dict, objective) -> dict:
    """Taguchi method: run an orthogonal array, analyze main effects, confirm the optimum.

    1. Run the array's rows (9 or 18 configurations instead of the full grid).
    2. For each factor, average the S/N ratio of the runs at each of its levels.
    3. The predicted optimum takes the level with the highest mean S/N for every factor.
    4. Run that predicted configuration once as a confirmation trial.
    Also returns main effects (per level), and each factor's percentage contribution to
    the variation of the S/N ratio (a simple ANOVA).
    """
    oa_name, columns = choose_orthogonal_array(search_space)
    array = orthogonal_array(oa_name)
    names = list(search_space)

    records, sn = [], []
    for row in array:
        params = {f: search_space[f][int(row[columns[f]])] for f in names}
        result = objective(params)
        records.append(_record(params, result, "oa"))
        sn.append(signal_to_noise_larger_is_better(result["fold_scores"]))
    sn = np.asarray(sn)
    scores = np.array([r["score"] for r in records])

    effects, best_level = [], {}
    for f in names:
        col = array[:, columns[f]]
        level_sn = [sn[col == k].mean() for k in range(len(search_space[f]))]
        level_score = [scores[col == k].mean() for k in range(len(search_space[f]))]
        for k, level in enumerate(search_space[f]):
            effects.append({"factor": f, "level": level, "mean_sn": level_sn[k], "mean_score": level_score[k]})
        best_level[f] = search_space[f][int(np.argmax(level_sn))]
    main_effects = pd.DataFrame(effects)

    # ANOVA-style contribution of each factor to the variation of the S/N ratio
    grand = sn.mean()
    ss_total = float(((sn - grand) ** 2).sum())
    contribution = {}
    for f in names:
        col = array[:, columns[f]]
        ss = sum((col == k).sum() * (sn[col == k].mean() - grand) ** 2 for k in range(len(search_space[f])))
        contribution[f] = 100.0 * float(ss) / ss_total if ss_total > 0 else 0.0
    contribution = pd.Series(contribution, name="contribution_%")

    confirmation = objective(best_level)
    records.append(_record(best_level, confirmation, "confirmation"))

    return _finish(
        "taguchi", search_space, records,
        oa=oa_name, sn_ratios=sn, main_effects=main_effects, contribution=contribution,
        predicted_params=best_level, predicted_score=confirmation["score"],
    )
