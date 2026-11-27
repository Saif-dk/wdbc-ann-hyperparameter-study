"""General helpers: configuration loading, seeding, logging, experiment tracking."""


def load_config(path: str = "config.yaml") -> dict:
    """Load the YAML config file and return it as a dict."""
    # TODO
    raise NotImplementedError


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and the DL framework for reproducible runs."""
    # TODO
    raise NotImplementedError


def log_run(config: dict, metrics: dict, artifacts: dict | None = None) -> None:
    """Record one experiment (config + metrics + optional figures) via MLflow or CSV."""
    # TODO
    raise NotImplementedError
