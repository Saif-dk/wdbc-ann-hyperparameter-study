"""Hyperparameter search strategies to compare.

1. Taguchi: orthogonal array over several factors + signal-to-noise analysis
2. Grid search
3. Random search
4. Bayesian optimization (Optuna)

Compare them on BOTH best score and compute cost (time / number of trials).
"""


def taguchi_search(search_space: dict, objective, config: dict) -> dict:
    """Run an orthogonal-array experiment and return per-factor level effects."""
    # TODO
    raise NotImplementedError


def grid_search(search_space: dict, objective, config: dict) -> dict:
    """Exhaustive search."""
    # TODO
    raise NotImplementedError


def random_search(search_space: dict, objective, config: dict) -> dict:
    """Random sampling of configurations."""
    # TODO
    raise NotImplementedError


def optuna_search(search_space: dict, objective, config: dict) -> dict:
    """Bayesian optimization with Optuna."""
    # TODO
    raise NotImplementedError
