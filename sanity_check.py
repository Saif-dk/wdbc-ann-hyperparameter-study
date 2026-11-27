"""Run from the repo root: python sanity_check.py"""
from src.utils import load_config, set_seed, log_run
from src.data import load_raw_data

config = load_config("config.yaml")
set_seed(config["seed"])

X, y = load_raw_data(config)
print("X shape:", X.shape)                     # expected (569, 30)
print("Class counts:\n", y.value_counts())     # expected 1 (malignant): 212, 0 (benign): 357
print("Missing values:", int(X.isna().sum().sum()))

log_run(config, {"n_samples": len(X), "n_features": X.shape[1]}, run_name="sanity_check")
print("Logged to", config["tracking"]["results_dir"] + "/metrics/runs.csv")
