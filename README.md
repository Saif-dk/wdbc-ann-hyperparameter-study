# Breast Cancer Classification with an ANN: reproduction, critique and a documented final model

A reproducible study of the **Wisconsin Diagnostic Breast Cancer (WDBC)** data set. It starts from a published
paper that tunes a one-hidden-layer neural network with the Taguchi method and reports 98.8 % accuracy,
reproduces it in Python, tests its claims with proper statistics, extends it in nine directions, and ends with
a **selected, registered and documented final model** and a small web interface.

> **Research project. Not a medical device and not for clinical use.** All results come from one public
> benchmark data set (569 patients) without external validation.

## What we found

| Question | Answer |
|---|---|
| Does the paper's 98.8 % hold? | It is reproducible on one split, but fragile: the same model scores 94 % to 99 % depending on the seed. Under repeated cross-validation (10 x 5) it is **97.6 %**, and only 20 % of folds reach 98.8 %. |
| Is 15 hidden neurons special? | No. 5 to 30 neurons are statistically indistinguishable (differences about ten times smaller than the fold noise). |
| Does tuning (Taguchi, grid, random, Optuna) help? | Methods differ in cost, not in quality. The best of 81 or 4374 configurations is not significantly better than the paper's default, and the Taguchi prediction step did not beat its own best run. |
| Can missed cancers be reduced? | Yes, but only by accepting false alarms: class weights and lower thresholds trade about **4 to 8 false alarms per missed cancer avoided**. The right operating point is a clinical decision. |
| Can the 30 features be reduced? | Keeping a handful of original features loses 2 to 5 points; PCA with 10 components or a correlation filter keeping about 20 features matches the full model. |
| Is the ANN better than classical models? | No. Tuned logistic regression and SVM are statistically tied with it; random forest and gradient boosting are significantly worse. |
| Are its probabilities trustworthy? | Yes: the ANN is already well calibrated (slope 1.1); Platt recalibration does not help. |
| What does it rely on? | Distributed, redundant families of features, dominated by the largest ("worst") values of nucleus size, texture, concavity and concave points. The 4 patients that every model misses are malignant tumours whose measurements look benign. |
| **Which model is final?** | Nested cross-validation with a selection rule fixed in advance: the four candidates are tied (97.6 % to 97.9 %), so the rule selects the simplest and most transparent one, **logistic regression**. No candidate demonstrated being better. |

Nested cross-validation (50 outer test folds, hyperparameters tuned only inside each training part):

| candidate | accuracy | recall | missed cancers / fold | Brier score |
|---|---|---|---|---|
| SVM | 97.86 % | 95.9 % | 0.86 | 0.0199 |
| **Logistic regression (selected)** | 97.75 % | 95.5 % | 0.94 | 0.0205 |
| ANN, paper-style | 97.61 % | 96.0 % | 0.84 | 0.0195 |
| ANN, tuned | 97.58 % | 95.9 % | 0.86 | 0.0211 |

The full story, with every decision and its reason, is in [`docs/PROJECT_DOCUMENTATION.md`](docs/PROJECT_DOCUMENTATION.md).

## How the study is organised

| Step | Notebook | Content |
|---|---|---|
| 1-2 | `01_eda` | Data quality, class balance, scales, correlations, outliers, PCA |
| 3-5 | `02_baseline` | Leak-free stratified split, metrics, reproduction of the paper's ANN, stability over seeds |
| 6 | `03_experiments` | Repeated stratified cross-validation, neuron-count sweep with paired tests |
| 7 | `04_hyperparameter_search` | Taguchi (L9, L18) vs grid vs random vs Optuna on score and cost |
| 8 | `05_recall_oriented` | Class weights, decision thresholds, cost view, confirmation on fresh folds |
| 9 | `06_feature_selection` | Correlation filter, ANOVA, mutual information, random forest, RFE, PCA; selection stability; leakage check |
| 10 | `07_baselines` | Tuned logistic regression, SVM, random forest, gradient boosting against the ANN |
| 11 | `08_calibration` | Brier score, ECE, reliability, Platt recalibration, confirmation of the cost comparison |
| 12 | `09_explainability` | Permutation importance (grouped), integrated gradients, SHAP, ablation test, hard cases |
| 13 | `10_nested_cv` | Nested cross-validation and the pre-declared selection rule |
| 14 | `scripts/` and `app/` | Final model, MLflow registry, model card, Streamlit interface |

## Repository structure

```
config.yaml                 every hyperparameter and setting (single source of truth)
src/
  utils.py data.py          configuration, seeding, run logging, data loading, leak-free split and preprocessing
  models.py train.py        ANN, training with early stopping, repeated cross-validation
  metrics.py threshold.py   metrics, statistical tests, decision thresholds and costs
  tuning.py                 Taguchi, grid, random and Optuna search
  features.py baselines.py  feature selection; classical comparison models
  calibration.py explain.py calibration; permutation importance, integrated gradients, SHAP
  nested.py final_model.py  nested cross-validation and selection rule; final model, operating points, model card
tests/                      148 tests (leakage, reproducibility, statistics, registry round trip, the app)
notebooks/                  01 to 10, one per question; each ends with written observations
scripts/register_final_model.py   build, save and register the final model
app/streamlit_app.py        interface (research demonstration)
models/                     generated: final model, model card, operating points
docs/                       PROJECT_DOCUMENTATION.md (decisions, files, results, caveats)
results/                    generated: figures and metric tables
```

## Installation

Developed on Python 3.14 (Windows) and checked on Python 3.12. A CPU is enough: the networks have about 500
parameters and no GPU is used.

```bash
git clone https://github.com/Saif-dk/wdbc-ann-hyperparameter-study.git
cd wdbc-ann-hyperparameter-study
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`requirements.txt` lists the direct dependencies; `requirements-lock.txt` records the exact versions used for the
reported results. Always install with `python -m pip` so that packages go into the active environment.

## Usage

**1. Check the installation.** All tests should pass (about one minute):

```bash
python -m pytest
```

**2. Run the notebooks in order** (`jupyter notebook notebooks/` or open them in VS Code with the `.venv`
kernel). Later notebooks reuse files written by earlier ones: notebook 07 writes the out-of-fold predictions
used by 08, 09 and 10; notebook 04 writes the grid used by 07 and 08; notebook 10 writes the selection decision
used by the final-model script. Typical runtimes with 12 workers range from a few minutes to about 20 minutes
per notebook. Set `evaluation.n_jobs` in `config.yaml` to the number of worker processes (1 = serial).

**3. Build, register and use the final model:**

```bash
python scripts/register_final_model.py              # builds the model, writes models/, registers it in MLflow
streamlit run app/streamlit_app.py                  # interface: single patient, CSV batch, model card
mlflow ui --backend-store-uri sqlite:///mlflow.db   # optional: browse runs and the model registry
```

The interface loads `wdbc-classifier@champion` from the local MLflow registry (fallback: `models/final_model.joblib`).
It scores a patient from the 30 measurements, shows each feature's exact contribution, lets the user choose the
operating point by the cost of a missed cancer, and warns about inputs outside the training range. Its default
cost ratio is a placeholder for a clinical decision.

## Reproducibility

- Every setting is in `config.yaml`; seeds are fixed and set by `set_seed`; results are identical for serial and parallel runs.
- Splitting, scaling and feature selection are fitted only on training samples; tests flip the labels of held-out
  samples to check that nothing leaks into tuning, selection or explanations.
- All models are compared on **the same folds** with paired Wilcoxon tests and Bonferroni correction; confidence
  intervals use the Nadeau-Bengio correction for overlapping training sets.
- The model-selection rule was written in `config.yaml` (and committed) before the nested results existed.
- Search and selection scores are re-checked on fresh folds or by nested cross-validation to expose optimism.

## Limitations

- One data set of 569 patients, no external validation; the four patients that every model misclassifies are
  malignant tumours that look benign on these measurements.
- Differences of a few tenths of a point are below the noise of the evaluation (fold standard deviation about 1.9
  points); "statistically tied" means undetectable here, not proven equal.
- Operating points and the interface's default cost ratio are illustrative; thresholds must come from clinicians.
- Feature attributions describe how a model uses correlated features, not causes of disease.
- The 30 inputs are measurements computed from digitized cell images, so the interface is a demonstration of the
  pipeline, not a tool for manual use.

## References

- **Reference paper:** *Artificial neural network with Taguchi method for robust classification model to improve
  classification accuracy of breast cancer*, PeerJ Computer Science (2021), https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/
- **Data set:** Wolberg, W.H., Street, W.N., Mangasarian, O.L. *Breast Cancer Wisconsin (Diagnostic)*, UCI Machine
  Learning Repository, https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic
  (a copy is bundled with scikit-learn as `load_breast_cancer`, which this project uses).
- Nadeau, C., Bengio, Y. *Inference for the generalization error*, Machine Learning 52 (2003) (corrected resampled variance).
- Libraries: PyTorch, scikit-learn, Optuna, SHAP, MLflow, Streamlit, pandas, NumPy, SciPy, Matplotlib, seaborn.




