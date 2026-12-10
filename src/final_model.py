"""The final model: fitting, operating points, explanations and the model card.

The model is the candidate chosen by the pre-declared rule of Step 13 (src/nested.py). To produce it,
the SAME tuning procedure that was evaluated in the nested cross-validation is run on all samples (inner
cross-validation over the candidate's grid), and the winning configuration is refitted on all samples.

Supported here: 'logreg' (fully, including exact explanations) and 'svm' (fit and predict only).
"""

import itertools
from datetime import date

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.model_selection import StratifiedKFold

from src.baselines import cross_validate_sklearn_proba, make_estimator
from src.calibration import calibration_by_fold, calibration_slope_intercept, expected_calibration_error
from src.metrics import summarize_cv
from src.nested import _fit_predict, _inner_scores, build_candidate_specs
from src.threshold import error_counts, evaluate_thresholds

SUPPORTED = ("logreg", "svm")


def _inner_log_loss(spec, X_arr, y_arr, config, seed) -> list:
    """Mean inner-CV log loss of every configuration (same inner folds and seeds as nested._inner_scores)."""
    from src.calibration import log_loss
    splits = list(StratifiedKFold(n_splits=spec["inner_folds"], shuffle=True, random_state=seed).split(X_arr, y_arr))
    out = []
    for params in spec["configs"]:
        vals = [log_loss(y_arr[b], _fit_predict(spec, params, X_arr[a], y_arr[a], X_arr[b], config, seed + 1000 * (j + 1)))
                for j, (a, b) in enumerate(splits)]
        out.append(float(np.mean(vals)))
    return out


def tune_on_all_data(config: dict, X, y, candidate: str, criterion: str = "accuracy"):
    """Run the inner-CV tuning of `candidate` on ALL samples.

    criterion 'accuracy' is the procedure evaluated in the nested cross-validation; 'log_loss' picks the
    configuration with the lowest inner log loss (a proper scoring rule: better suited when the
    probabilities are used with a threshold). Returns (best params, {params: score}).
    """
    if candidate not in SUPPORTED:
        raise ValueError(f"Only {SUPPORTED} can be built as a final model here, got {candidate!r}")
    spec = build_candidate_specs(config)[candidate]
    X_arr, y_arr = np.asarray(X, dtype=np.float32), np.asarray(y)
    if criterion == "accuracy":
        scores = _inner_scores(spec, X_arr, y_arr, config, config["seed"])
        best = int(np.argmax(scores))                                 # first best on ties, as in the nested CV
    elif criterion == "log_loss":
        scores = _inner_log_loss(spec, X_arr, y_arr, config, config["seed"])
        best = int(np.argmin(scores))
    else:
        raise ValueError("criterion must be 'accuracy' or 'log_loss'")
    return spec["configs"][best], {str(c): s for c, s in zip(spec["configs"], scores)}


def grid_sensitivity(config: dict, X, y, candidate: str, n_jobs=None) -> pd.DataFrame:
    """Cross-validated performance of EVERY configuration of the candidate's grid (outer folds of the config).

    Shows how flat or sharp the tuning surface is: columns accuracy, recall, fn, fp, auc, brier, log_loss,
    calibration_slope (1 = calibrated; above 1 = underconfident), ece.
    """
    spec = build_candidate_specs(config)[candidate]
    rows = []
    for params in spec["configs"]:
        p = cross_validate_sklearn_proba(candidate, params, X, y, config, n_jobs=n_jobs)
        d, fc, t = evaluate_thresholds(p, [0.5]), calibration_by_fold(p), p[p["split"] == "test"]
        slope, _ = calibration_slope_intercept(t["y_true"], t["proba"])
        rows.append({**{f"{k}": v for k, v in params.items()}, "accuracy": d.accuracy.mean(), "recall": d.recall.mean(),
                     "fn": d.fn.mean(), "fp": d.fp.mean(), "auc": d.roc_auc.mean(), "brier": fc.brier.mean(),
                     "log_loss": fc.log_loss.mean(), "calibration_slope": slope,
                     "ece": expected_calibration_error(t["y_true"], t["proba"])})
    return pd.DataFrame(rows)


def calibration_summary(preds: pd.DataFrame) -> dict:
    """Brier score, log loss, ECE and calibration slope / intercept of out-of-fold predictions."""
    t = preds[preds["split"] == "test"]
    fc = calibration_by_fold(preds)
    slope, intercept = calibration_slope_intercept(t["y_true"], t["proba"])
    return {"brier": float(fc.brier.mean()), "log_loss": float(fc.log_loss.mean()),
            "ece": float(expected_calibration_error(t["y_true"], t["proba"])), "slope": slope, "intercept": intercept}


def fit_final_pipeline(config: dict, X: pd.DataFrame, y, candidate: str, params: dict) -> Pipeline:
    """Scaler + classifier fitted on all samples. Fitted on a DataFrame so that the column names are stored
    and later inputs can be checked against them."""
    pipe = Pipeline([("scaler", StandardScaler()), ("model", make_estimator(candidate, params, config["seed"]))])
    return pipe.fit(X, np.asarray(y))


def linear_contributions(pipe: Pipeline, row) -> pd.DataFrame:
    """Exact per-feature contributions to the log-odds of malignancy for a logistic-regression pipeline.

    contribution_j = coef_j * z_j, where z = standardized value (0 = the average training patient), so
    sum(contributions) + intercept = log-odds. For a linear model this equals the SHAP value relative to
    the average patient.
    """
    scaler, model = pipe.named_steps["scaler"], pipe.named_steps["model"]
    if not hasattr(model, "coef_"):
        raise ValueError("Exact contributions need a linear model (logistic regression)")
    names = list(pipe.feature_names_in_)
    x = pd.DataFrame([row], columns=names) if not isinstance(row, pd.DataFrame) else row[names]
    z = scaler.transform(x)[0]
    return pd.DataFrame({"feature": names, "value": x.iloc[0].to_numpy(), "standardized": z,
                         "contribution": model.coef_[0] * z}).set_index("feature")


def operating_points(preds: pd.DataFrame, ratios, fine) -> pd.DataFrame:
    """For every cost ratio, the threshold with the lowest mean cost per fold on out-of-fold predictions.

    cost = ratio * FN + FP (in units of one false alarm). Rows: cost_ratio, threshold, fn_per_fold,
    fp_per_fold, cost_per_fold, recall_proxy (1 - FN / malignant per fold). The thresholds are picked on
    the same predictions that give the numbers, so they are somewhat optimistic.
    """
    grid = np.linspace(fine["start"], fine["stop"], fine["n"])
    counts = error_counts(preds, grid).groupby("threshold")[["fn", "fp"]].mean()
    n_pos = preds[preds["split"] == "test"].groupby(["repeat", "fold"])["y_true"].sum().mean()
    rows = []
    for r in ratios:
        cost = r * counts["fn"] + counts["fp"]
        t = float(cost.idxmin())
        rows.append({"cost_ratio": r, "threshold": round(t, 3), "fn_per_fold": counts.loc[t, "fn"], "fp_per_fold": counts.loc[t, "fp"],
                     "cost_per_fold": float(cost.min()), "recall_proxy": 1 - counts.loc[t, "fn"] / n_pos})
    return pd.DataFrame(rows)


def build_model_card(info: dict) -> str:
    """Markdown model card from a dict of facts (see scripts/register_final_model.py for the keys)."""
    perf = info["nested_performance"]
    ci = info.get("accuracy_ci")
    ci_txt = f" (corrected 95 % interval {ci[0]:.1%} to {ci[1]:.1%})" if ci else ""
    ops = info["operating_points"]
    auc = perf.get("AUC")
    auc_txt = f"{auc:.4f}" if auc is not None and auc == auc else "n/a"
    op_rows = "\n".join(f"| {o['cost_ratio']} | {o['threshold']:.3f} | {o['fn_per_fold']:.2f} | {o['fp_per_fold']:.2f} | {o['recall_proxy']:.1%} |" for o in ops)
    default = next(o for o in ops if o["cost_ratio"] == info["default_cost_ratio"])
    return f"""# Model card: {info['model_name']}

*Research demonstration. Not a medical device and not validated for clinical use.*

## Model details
- **Type:** {info['candidate_label']} on standardized inputs ({info['params_text']}), fitted on all {info['n_samples']} patients of the Wisconsin Diagnostic Breast Cancer data set.
- **Output:** probability that the nucleus measurements come from a **malignant** tumour (positive class).
- **How it was chosen:** nested cross-validation of four candidates (logistic regression, SVM, paper-style ANN, tuned ANN) and a selection rule fixed before the results (fingerprint `{info['rule_fingerprint']}`). Outcome of the rule: {' '.join(info['selection_steps'])}
- **Trained:** {info['date']}. {info['tuning_text']}

## Intended use and limits
- **Intended use:** demonstration of a validated modelling pipeline on a public benchmark; a second-reader style risk score from 30 nucleus measurements of a fine-needle aspirate.
- **Not intended for:** clinical decisions, other tumour types, other measurement protocols, or patients outside the data's population.
- **Inputs:** 30 numeric features (mean, standard error and worst value of ten nucleus measurements), computed from digitized images. Values outside the training range are flagged in the interface.

## Performance (nested cross-validation, {info['n_outer_folds']} outer test folds, default threshold 0.5)
| metric | value |
|---|---|
| accuracy | {perf['accuracy']:.2%}{ci_txt} |
| recall (malignant caught) | {perf['recall']:.2%} |
| ROC-AUC | {auc_txt} |
| Brier score | {perf['brier']:.4f} |
| missed cancers per test fold (about 21 malignant) | {perf['missed cancers/fold']:.2f} |

Nested accuracy of the candidates: {info['candidates_text']}. The estimates come from one data set and are not external validation.

## Final configuration, cross-validated (same 50 folds; slightly optimistic because the regularization was tuned on all data)
| metric | value |
|---|---|
| accuracy | {info['final_cv']['accuracy']:.2%} |
| recall | {info['final_cv']['recall']:.2%} |
| missed cancers per fold / false alarms per fold | {info['final_cv']['fn']:.2f} / {info['final_cv']['fp']:.2f} |
| Brier score / log loss | {info['calibration']['brier']:.4f} / {info['calibration']['log_loss']:.4f} |
| calibration slope (1 = calibrated) / expected calibration error | {info['calibration']['slope']:.2f} / {info['calibration']['ece']:.3f} |

## Operating points (threshold depends on how costly a missed cancer is)
One missed cancer is treated as equal to *ratio* false alarms. Out-of-fold results of the final configuration per test fold (about 57 patients):

| cost ratio | threshold | missed cancers | false alarms | recall |
|---|---|---|---|---|
{op_rows}

The interface starts with ratio {info['default_cost_ratio']} (threshold {default['threshold']:.3f}). **This default is a placeholder, not a clinical recommendation:** the cost ratio must come from clinicians. Thresholds were chosen on the same out-of-fold predictions that give these numbers, so the numbers are somewhat optimistic.

## Known failure cases
Four malignant patients in the data (rows 40, 73, 135, 297) are misclassified by every model tested (logistic regression, SVM, random forest, gradient boosting, ANN): their measurements look benign. No threshold within reason recovers all of them. Expect missed cancers of this kind.

## Explanations
The model is linear in the standardized features: the interface shows each feature's exact contribution to the log-odds relative to the average training patient. Contributions describe how the model uses the features, not causes; many features are strongly correlated (radius, perimeter, area), so credit is shared among them.

## Reproduction
`python scripts/register_final_model.py` (after notebook 10) rebuilds the model, the operating points and this card from `config.yaml`; every experiment is documented in `docs/PROJECT_DOCUMENTATION.md`.
"""
