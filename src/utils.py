"""General helpers: configuration loading, seeding, and experiment logging."""

import os
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def load_config(path: str = "config.yaml") -> dict:
    """Load the YAML config file and return it as a dict.

    Single source of truth for every hyperparameter: nothing should be
    hardcoded in notebooks or modules.
    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (if installed) for reproducible runs.

    Note: full determinism on GPU may need extra flags; on CPU with a tiny
    dataset like WDBC this is enough to get identical results across runs.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass  # PyTorch not installed (or you chose TensorFlow): skip silently


def _flatten(d: dict, prefix: str = "") -> dict:
    """Flatten nested dicts: {'model': {'l2': 0}} -> {'model.l2': 0}."""
    flat = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, prefix=f"{name}."))
        else:
            flat[name] = value
    return flat


def log_run(config: dict, metrics: dict, run_name: str = "") -> None:
    """Append one experiment (flattened config + metrics) to results/metrics/runs.csv.

    Every run becomes one row, so the Results chapter of the report can be built
    directly from this file. MLflow can be added later without changing callers.
    """
    out_dir = Path(config["tracking"]["results_dir"]) / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "runs.csv"

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_name": run_name,
        **{f"cfg.{k}": v for k, v in _flatten(config).items()},
        **{f"metric.{k}": v for k, v in metrics.items()},
    }
    new = pd.DataFrame([row])

    if out_file.exists():
        # concat aligns columns, so adding new config keys later won't break the file
        new = pd.concat([pd.read_csv(out_file), new], ignore_index=True)
    new.to_csv(out_file, index=False)
