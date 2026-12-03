# Project Documentation

**Project:** Breast cancer classification with an Artificial Neural Network (WDBC dataset)
**Reference paper:** *Artificial neural network with Taguchi method for robust classification model to improve classification accuracy of breast cancer* (PMC7924699).
**Dataset:** Breast Cancer Wisconsin (Diagnostic), UCI ML Repository (ID 17).

> **How to use this document.** It records what was built, why each step was taken, and what every file in the repository is for. It is meant as a working reference for the final report, the README, and the Week 13 validation session. Items marked **[verify]** are things to double-check before submission.

---

## 1. Purpose and current status

The course requires an ANN classifier with hyperparameter tuning and evaluation (accuracy, precision, recall, F1, confusion matrix, ROC-AUC), reproducible code, a PDF report and a presentation. The instructor also expects the project to go **beyond reproducing the paper**: identify its limitations and add original contributions.

Our strategy is therefore:

1. Reproduce the paper's baseline faithfully, in Python.
2. Show with proper statistics where the paper's evaluation is weak.
3. Add our own contributions on top (planned: a rigorous comparison of hyperparameter-search methods including Taguchi, rigorous evaluation, and a recall-oriented analysis).

| Step | Content | Status |
|---|---|---|
| 0 | Planning, repository scaffold, Git, environment | Done |
| 1 | Config, seeding, run logging, data loading | Done, tested |
| 2 | Exploratory data analysis (`01_eda.ipynb`) | Done |
| 3 | Stratified split and leak-free preprocessing | Done, tested |
| 4 | Metrics, plots, paired statistical test | Done, tested |
| 5 | Baseline ANN, training loop, baseline notebook | Done, tested |
| 6 | Repeated cross-validation and neuron-count sweep | Done; results in section 3, Step 6 |
| 7 | Hyperparameter search comparison (Taguchi / grid / random / Optuna) | Done; results in section 3, Step 7 |
| 8+ | Feature selection, recall-oriented learning, fair baselines, explainability, report and slides | Planned |

---

## 2. What the reference paper does, and the weaknesses we target

The paper trains a single-hidden-layer ANN on WDBC and uses the Taguchi method to choose the number of hidden neurons. It reports about 98.8 % test accuracy with 15 neurons.

Weaknesses identified while reading it (these are the basis for our added value):

- **Tiny test set.** A 15 % test split is about 85 samples, so one sample is about 1.2 percentage points of accuracy. Small reported gains are within one sample.
- **Single split, no statistics.** Results come from one partition, with no repeated evaluation, confidence intervals or significance tests.
- **Weak or untuned baselines** in the model comparison.
- **Only one hyperparameter is tuned** (neuron count in a narrow range). Learning rate, epochs, optimizer, depth and regularization are not explored.
- **Accuracy is the headline metric.** In cancer screening a false negative (a missed malignant case) is far more costly than a false positive; the paper acknowledges this but does not address it.
- **Possible input inconsistency [verify]:** the paper mentions 31 input neurons while the dataset has 30 features. We guard against an identifier column leaking into the inputs.

---

## 3. Chronological record: what we did and why

### Step 0: Planning and project setup

**What:** Read the assignment and the paper; listed weaknesses; drafted a roadmap; created a repository scaffold; set up Git and a virtual environment.

**Why:**
- The assignment explicitly rewards critical thinking and improvements, so identifying the paper's limitations first gives every later step a purpose.
- **Lightweight MLOps only.** Full MLOps (CI/CD, serving, containers) is not graded and would consume time needed for experiments. What *is* graded is reproducibility, so we adopted version control, a pinned environment, a central config file, fixed seeds and logged results.
- A fixed repository structure (code in `src/`, notebooks for exploration, results in `results/`) keeps logic reusable and notebooks short.

**Environment issues solved along the way (worth remembering):**
- `pip` and `python` pointed to different interpreters (a regular Python 3.14 vs an MSYS2 Python without pip). Fix: create a virtual environment with the Windows launcher, activate it with `.\.venv\Scripts\Activate.ps1`, and always install with `python -m pip`.
- `git push` failed with "src refspec main does not match any" because no commit existed yet. Fix: `git add .`, `git commit`, `git branch -M main`, then push.
- No GPU is needed: the dataset has 569 rows and the network has about 500 parameters. PyTorch 2.15 (CPU build) installs on Python 3.14.

### Step 1: Foundation (`utils.py`, `data.py` loader, `sanity_check.py`)

**What:** Config loading, seeding, run logging, and a data loader.

**Why:**
- A **single `config.yaml`** means no hyperparameter is hardcoded; every experiment is described by its config.
- **Seeding** (Python, NumPy, PyTorch) makes results repeatable, which the assignment requires.
- **Run logging to CSV** turns each experiment into one row, so the Results chapter can be built from data instead of memory.
- **Labels flipped so malignant = 1.** scikit-learn encodes malignant as 0. We flip it so the positive class is malignant; then "recall" literally means "fraction of cancers caught" and a false negative is a missed cancer. Getting this wrong would silently invert the whole medical analysis.
- **scikit-learn copy of the data first.** It is the same WDBC data, loads in one line, has no manual download and already has no ID column; the UCI CSV loader was left for later.
- A **drop-columns safeguard** removes identifier columns, addressing the paper's possible 31-input inconsistency.

### Step 2: Exploratory data analysis

**What:** `01_eda.ipynb`: data quality, class balance, feature scales, class separation per feature, correlations, skewness and outliers, PCA.

**Why and what it told us:**

| Finding | Consequence for the project |
|---|---|
| 569 samples, 30 features, no missing values, no duplicates | No cleaning needed once the ID is dropped |
| 357 benign (62.7 %) vs 212 malignant (37.3 %) | Always predicting "benign" gets 62.7 %, so accuracy alone is weak; use stratified splits and report recall/F1/AUC |
| Feature ranges differ by orders of magnitude | Scaling is mandatory, fitted on training data only |
| Strongest features: `worst concave points`, `worst perimeter`, `mean concave points` | Many features are weak individually |
| 21 feature pairs with absolute correlation above 0.9 (radius / perimeter / area nearly identical) | Justifies a feature-selection / PCA experiment (10 PCA components keep 95 % of the variance) |
| Skewed error features; 171 of 569 rows contain at least one IQR outlier, mostly malignant (54 % of malignant vs 16 % of benign rows) | Outliers are likely genuine large tumours, so they are **kept**; standardization is the safer treatment |
| First two principal components explain about 63 % of variance and already separate most classes | Explains why accuracies are high and why borderline samples decide differences between models |

### Step 3: Splitting and preprocessing

**What:** `split_data` (stratified 70/15/15) and `build_preprocessor` (scikit-learn Pipeline with a `StandardScaler`, optional PCA), plus tests.

**Why:**
- **Data leakage is the most common silent error.** Scaling before splitting lets test-set information influence training and inflates results without any error message. The scaler is therefore fitted on training data only, inside a Pipeline, so that inside cross-validation it is refitted on every training fold.
- **Test set cut first and never used for decisions;** the validation set is used for early stopping and tuning.
- **Stratification** keeps the malignant ratio (about 37 %) the same in all subsets, which matters with only about 86 samples per subset.
- **70/15/15** matches the paper, so the baseline reproduction is comparable.
- Split sizes come out as 397 / 86 / 86.

### Step 4: Metrics and statistics

**What:** `compute_metrics`, confusion-matrix and ROC plots, a paired Wilcoxon test, and later `summarize_cv`.

**Why:**
- The assignment lists exactly these metrics (accuracy, precision, recall, F1, confusion matrix, ROC-AUC); every experiment reports through one module so numbers are always computed the same way.
- **Specificity and the raw counts (TN, FP, FN, TP)** are included because the number of missed cancers is the clinically important quantity.
- **Tests with a hand-computed example** (TP=2, FN=1, FP=1, TN=4, ROC-AUC 14/15) ensure the code is correct *before* any model exists.
- **Paired Wilcoxon test** lets us attach a p-value to claims such as "model A beats model B", as long as both were scored on the same folds.

### Step 5: Baseline ANN

**What:** `build_ann`, `train_model`, `predict_proba`, and `02_baseline.ipynb` reproducing the paper's setup (one hidden layer, 15 sigmoid neurons).

**Why (design choices):**
- **One output logit with `BCEWithLogitsLoss`:** the standard, numerically stable setup for binary classification; sigmoid is applied only at prediction time to get P(malignant).
- **Adam optimizer** (from the config); the paper used MATLAB's training, so exact numbers are not expected to match.
- **Early stopping on validation loss** and restoring the best epoch, so the test set stays untouched.
- **Seeded batch shuffling** for exact reproducibility.
- L2 regularization is applied as optimizer weight decay, not as part of the architecture.

**What it showed (reference run):**
- Seed 42: about 98.8 % test accuracy (85 of 86 correct, one missed cancer, no false positives), matching the paper's headline figure. The reference setup is reproducible in Python.
- **Fragility:** over 10 seeds (different split *and* initialization) accuracy ranged from about 94.2 % to 98.8 % (mean about 96.5 %, standard deviation about 1.6 points) and missed cancers ranged from 1 to 4. The paper's number sits at the top of this range.
- Several runs reached the 200-epoch limit, so learning rate and epochs matter as hyperparameters that the paper does not explore.

This directly motivates Step 6.

### Step 6: Repeated cross-validation and the neuron sweep

**What:** `cross_validate` (repeated stratified 10-fold, 5 repeats = 50 trainings per model), `summarize_cv`, and `03_experiments.ipynb` with the baseline CV and a hidden-width sweep (5, 10, 15, 20, 25, 30 neurons).

**Why:**
- A single split cannot separate models that differ by a fraction of a percent; averaging over 50 folds can.
- **No leakage inside each fold:** the test fold is set aside, 15 % of the remaining training data is held out for early stopping, and the scaler is fitted on the rest only.
- **Same folds for all models** (seeded splitter), which makes paired tests valid.
- **Nadeau-Bengio corrected confidence intervals:** fold scores share training data, so a naive interval (std divided by the square root of n) is far too narrow.
- **Bonferroni-corrected Wilcoxon tests** compare each width against 15 neurons, because five comparisons are made at once.
- The question tested: *is 15 neurons actually special?* The paper's Taguchi search implies it is.

**Results (50 folds per width, from the user's own run):**

| Hidden neurons | Accuracy (mean ± std) | Recall | Missed cancers per fold | Folds that hit the 200-epoch limit |
|---|---|---|---|---|
| 5 | 97.79 % ± 1.77 | 96.03 % | 0.84 | 86 % |
| 10 | 97.65 % ± 1.90 | 96.03 % | 0.84 | 60 % |
| 15 (paper) | 97.61 % ± 1.83 | 96.03 % | 0.84 | 42 % |
| 20 | 97.72 % ± 1.82 | 96.22 % | 0.80 | 36 % |
| 25 | 97.65 % ± 1.83 | 96.22 % | 0.80 | 28 % |
| 30 | 97.65 % ± 1.93 | 96.22 % | 0.80 | 32 % |

**What it showed:**
- **The baseline's CV accuracy is 97.6 %** (corrected 95 % CI about 96.3 % to 99.0 %), and only 20 % of folds reach the paper's 98.8 %. The paper's figure is at the upper edge of the model's range.
- **15 neurons is not special.** Mean accuracies differ by 0.18 points across 5 to 30 neurons, about ten times less than the fold-to-fold standard deviation. Paired Wilcoxon tests against 15 neurons give p-values from 0.10 to 0.59, none below the Bonferroni threshold of 0.01; a Friedman test across all widths gives p = 0.42 (run outside the notebook).
- **Recall is flat** at about 96 % (about 8 of 212 malignant cases missed per full pass) whatever the width, so it is not a capacity problem.
- **The 200-epoch limit is a confounder:** narrow networks hit it far more often (86 % of folds at 5 neurons vs 28-32 % at 25-30). Learning rate, epochs and optimizer matter, and the paper's neuron-only search ignores them.
- The baseline CV numbers from the user's machine matched the reference run to four decimals.

The full written observations are in `03_observations.md` (paste them into the notebook's Observations cell).

### Step 7: Hyperparameter search comparison (Taguchi vs grid vs random vs Optuna)

**What:** `src/tuning.py` (the four search methods, a cached trial evaluator, orthogonal arrays L9 and L18, S/N ratio and main-effect analysis), `tests/test_tuning.py`, a `tuning` block in `config.yaml`, and `notebooks/04_hyperparameter_search.ipynb`.

**Why:**
- The paper tunes one factor (the neuron count) with the Taguchi method. Step 6 showed that this factor does not matter, so the natural question is whether the method is useful when several factors are tuned at once, and how it compares with the standard alternatives.
- **Experiment A** (4 factors x 3 levels = 81 configurations) is small enough for a full grid, which gives the **true optimum**, so every method can be judged by its regret. **Experiment B** (8 factors, 4374 configurations) is where a grid is impossible and Taguchi is supposed to be useful.
- **Fairness rules:** the same evaluator for all methods (5-fold x 2-repeat CV, same folds and seeds); each method is charged the original cost of every distinct configuration it asks for; the selected configuration is the best *observed* trial; winners are re-evaluated with the full 10 x 5 CV on the same folds and compared to the baseline with paired tests, to expose the optimism of the search score.
- **Taguchi details:** the S/N ratio ("larger is better") is computed over the fold scores, so it rewards a high mean and low variability; main effects and a simple ANOVA give each factor's contribution; a confirmation run tests the predicted optimum.

**Results (from the user's own run):**

| | Experiment A (81 configs) | Experiment B (4374 configs) |
|---|---|---|
| Taguchi | 10 trials, 63 s, best 97.71 % (top 7 % of the space) | 19 trials, 69 s, best 97.89 % |
| Random search | 10 trials: 97.69 %; 27 trials: 97.80 % | 19 trials: 97.80 %; 54 trials: 97.89 % (295 s) |
| Optuna | 10 trials: 97.72 %; 27 trials: 97.86 % (regret 0.04 points, 120 s) | 19 trials: 97.81 %; 54 trials: 97.98 % (237 s) |
| Grid | 81 trials, 427 s, best 97.89 % (ground truth) | not feasible |

- **The landscape is flat:** in A, tuning-CV accuracy ranges from 96.8 % to 97.9 %, and the paper-style baseline ranks 19th of 81, only 0.35 points below the best.
- **No tuned winner is significantly better than the baseline** in the 10 x 5 evaluation (smallest p = 0.058 in B, 0.17 in A; all after Bonferroni correction not significant). Accuracy of about 97.6 to 97.9 % looks like a ceiling for this model and these features.
- **Methods differ in cost, not in final quality.** A handful of trials finds configurations in the top 7 %. At equal budget Taguchi is not better than random search; Optuna is best with a moderate budget; Taguchi is the cheapest and gives interpretable main effects (learning rate and activation dominate; batch size and dropout barely matter).
- **Taguchi's predicted optimum scored below its best array run in both experiments** (A: 97.63 % vs 97.71 %; B: 97.63 % vs 97.89 %), so the additivity assumption is only approximate.
- **Optimism gap:** the search score overstates the 50-fold estimate by 0.07 to 0.21 points.
- **Recall stays at about 96 %** (about 0.8 to 1.0 missed cancers per fold) for every model: tuning for accuracy does not reduce false negatives.

The full written observations are in `04_observations.md` (paste them into the notebook's Observations cell).

---

## 4. File-by-file reference

### 4.1 Repository tree

```
breast-cancer-ann/
├── README.md
├── requirements.txt
├── requirements-lock.txt
├── config.yaml
├── pytest.ini
├── .gitignore
├── sanity_check.py
├── data/
│   └── README.md
├── docs/
│   └── PROJECT_DOCUMENTATION.md        (this file)
├── src/
│   ├── __init__.py
│   ├── utils.py
│   ├── data.py
│   ├── models.py
│   ├── train.py
│   ├── metrics.py
│   └── tuning.py
├── tests/
│   ├── test_data.py
│   ├── test_metrics.py
│   ├── test_models.py
│   ├── test_cv.py
│   └── test_tuning.py
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_experiments.ipynb
│   └── 04_hyperparameter_search.ipynb
├── results/
│   ├── figures/                        (generated PNGs)
│   └── metrics/                        (generated CSVs)
└── reports/                            (final report and slides, later)
```

### 4.2 Root files

| File | Purpose | Why it exists |
|---|---|---|
| `README.md` | Project overview, installation, run instructions, reproducibility notes | Required by the assignment; the first thing an instructor reads. Still contains TODO placeholders (team names, innovations, references) |
| `requirements.txt` | Readable list of direct dependencies | One-command environment setup (`python -m pip install -r requirements.txt`) |
| `requirements-lock.txt` | Exact versions of everything installed (generated with `pip freeze`) | Lets an instructor recreate the exact environment behind the reported results. Regenerate before final submission |
| `config.yaml` | Central configuration: seed, split sizes, model, training, evaluation, tuning, tracking | Single source of truth for hyperparameters; every experiment is defined by it |
| `pytest.ini` | Tells pytest where tests are and adds the repo root to the import path | Lets tests do `from src... import ...` |
| `.gitignore` | Excludes `.venv/`, caches, data files, model weights, MLflow runs | Keeps the repository clean and small |
| `sanity_check.py` | Loads config and data, seeds, prints shape / class counts / missing values, logs one row | Quick end-to-end check that the foundation works (expected: 569 x 30, 357 benign / 212 malignant). It also appends a `sanity_check` row to `runs.csv`, which you can delete from that file |

### 4.3 `data/`

| File | Purpose |
|---|---|
| `data/README.md` | Describes the dataset (size, features, target, source URL) and how to obtain it. Data files themselves are git-ignored; the code currently uses the scikit-learn copy |

### 4.4 `src/` (reusable code)

**`src/utils.py`**: general helpers.
- `load_config(path)`: reads `config.yaml`.
- `set_seed(seed)`: seeds Python, NumPy and PyTorch for reproducibility.
- `log_run(config, metrics, run_name)`: appends one row (flattened config plus metrics) to `results/metrics/runs.csv`. This is the raw material for the report's results tables.

**`src/data.py`**: everything about data.
- `load_raw_data(config)`: returns features `X` and labels `y` with **1 = malignant**; drops identifier columns listed in the config. The `uci` source is not implemented yet.
- `split_data(X, y, config)`: stratified train / validation / test split (70 / 15 / 15), test cut first.
- `build_preprocessor(config)`: returns an **unfitted** Pipeline (`StandardScaler`, optional PCA) so it can be fitted on training data only.

**`src/models.py`**: model definitions.
- `build_ann(input_dim, config)`: a configurable fully connected network (hidden layers, activation, dropout), with one output logit. Default is the paper's 15 sigmoid neurons.
- `build_baselines(config)`: stub for tuned non-ANN comparison models (logistic regression, SVM, random forest, boosting), planned.

**`src/train.py`**: training and cross-validation.
- `train_model(...)`: mini-batch training with early stopping on validation loss, restoring the best epoch; returns the model and a history (losses, validation accuracy, best epoch).
- `predict_proba(model, X)`: P(malignant) as a NumPy array.
- `cross_validate(model_builder, X, y, config, n_jobs, threshold)`: repeated stratified k-fold CV returning one row of metrics per fold; optionally parallel. Internal helpers `_cv_splits`, `_prepare_fold`, `_run_fold` generate folds, build leak-free fold data, and train/evaluate one fold.
- `run_experiment(config)`: stub for a full pipeline entry point, planned.

**`src/metrics.py`**: evaluation.
- `compute_metrics(y_true, y_pred, y_proba)`: accuracy, precision, recall, F1, specificity, ROC-AUC, TN/FP/FN/TP as plain numbers.
- `plot_confusion_matrix`, `plot_roc_curve`: figures, optionally saved.
- `statistical_comparison(a, b, alpha)`: paired Wilcoxon signed-rank test on scores from the same folds.
- `summarize_cv(per_fold, n_splits)`: mean, std, min, max and a Nadeau-Bengio-corrected 95 % confidence interval.

**`src/tuning.py`**: hyperparameter search (the project's main contribution).
- `TrialEvaluator`: scores a parameter dict by repeated CV (default 5 x 2) with a cache; each result keeps its original wall time so every method is charged the true cost.
- `apply_params(base_config, params)`: applies tuning parameters (width, layers, activation, learning rate, epochs, batch size, L2, dropout) to a copy of the config.
- `grid_search`, `random_search` (distinct configurations, prefix property across budgets), `optuna_search` (TPE sampler, seeded) and `taguchi_search` (L9 / L18 orthogonal arrays, S/N ratio, main effects, ANOVA contributions, confirmation run).
- Helpers: `orthogonal_array`, `choose_orthogonal_array`, `signal_to_noise_larger_is_better`, `best_of_first`, `search_space_size`.

### 4.5 `tests/` (55 tests)

| File | Tests | What it guards against |
|---|---|---|
| `test_data.py` | 9 | Wrong class encoding; wrong split sizes; samples in two subsets; features/labels misaligned; broken stratification; non-reproducible splits; invalid sizes; **scaler statistics leaking from the full dataset**; preprocessor returned already fitted |
| `test_metrics.py` | 14 | Wrong metric values (checked against hand-computed numbers); crashes on edge cases (no positive predictions, perfect and all-wrong classifiers); NaN AUC without probabilities; non-numeric outputs; plot saving; wrong statistical-test behaviour; incorrect CI formula |
| `test_models.py` | 10 | Wrong output shape or parameter count (481 for 30-15-1); architecture not following the config; unknown activation/optimizer; non-reproducible initialization or training; training not reducing loss; early stopping not triggering; **best weights not restored**; probabilities outside [0, 1] |
| `test_cv.py` | 7 | **Train/test overlap in any fold**; samples not tested exactly once per repeat; unstratified folds; **fold-level scaling leakage**; wrong output format; non-reproducible CV; parallel results differing from serial |
| `test_tuning.py` | 15 | Non-orthogonal or unbalanced orthogonal arrays; wrong array choice; wrong S/N formula or robustness behaviour; config mutation or wrong parameter mapping; grid missing or repeating configurations; random search duplicates, non-reproducibility or broken budget prefixes; **Taguchi failing to find the optimum of a known additive landscape**; wrong main-effect or contribution values; Optuna non-reproducibility; evaluator cache errors; end-to-end smoke test with real training |

Run all of them from the repo root with `python -m pytest`. Expected: `55 passed`.

### 4.6 `notebooks/`

| Notebook | Purpose | Main outputs |
|---|---|---|
| `01_eda.ipynb` | Understand the data before modelling; ends with written observations and the decisions they imply | `eda_class_balance.png`, `eda_feature_scales.png`, `eda_feature_separation.png`, `eda_top_feature_distributions.png`, `eda_correlation_heatmap.png`, `eda_pca.png` |
| `02_baseline.ipynb` | Reproduce the paper's ANN; evaluate on validation and test; compare to the paper; show seed variability | `baseline_learning_curves.png`, `baseline_confusion_matrix.png`, `baseline_roc.png`, `baseline_seed_variability.png`; one row in `runs.csv` |
| `03_experiments.ipynb` | Repeated CV for the baseline and the hidden-width sweep with paired tests | `cv_baseline_distribution.png`, `cv_neurons_sweep.png`, `results/metrics/cv_hidden_neurons.csv` |
| `04_hyperparameter_search.ipynb` | Experiment A (81 configurations, grid as ground truth) and Experiment B (8 factors): Taguchi vs grid vs random vs Optuna on score and cost; winners re-evaluated with 10 x 5 CV | `search_a_landscape.png`, `search_a_taguchi_main_effects.png`, `search_a_convergence.png`, `search_b_convergence.png`; `search_a_*.csv`, `search_b_*.csv` in `results/metrics/` |

### 4.7 `results/` and `reports/`

- `results/figures/`: all generated plots (used directly in the report and slides).
- `results/metrics/runs.csv`: one row per logged experiment (config plus metrics).
- `results/metrics/cv_hidden_neurons.csv`: per-fold results for each tested width (source of the sweep table).
- `results/metrics/search_a_*.csv`, `search_b_*.csv`: every trial of every search method, the method comparison tables and the per-fold results of the re-evaluated winners.
- `reports/`: reserved for the final PDF report and the PowerPoint presentation.

---

## 5. Key design decisions at a glance

| Decision | Alternative | Reason |
|---|---|---|
| Malignant = positive class (1) | Keep scikit-learn's encoding | Recall and false negatives then have the clinically meaningful interpretation |
| Scaler fitted on training data only, inside a Pipeline | Scale the whole dataset first | Prevents leakage; required for honest evaluation |
| Stratified 70 / 15 / 15, test set cut first | Random split | Preserves class ratio; mirrors the paper; keeps the test set clean |
| Single logit + `BCEWithLogitsLoss` | Sigmoid output + BCE | Numerically stable standard practice |
| Early stopping on validation loss with best-weight restore | Fixed number of epochs | Avoids overfitting and avoids using the test set for stopping |
| Repeated stratified CV (10 x 5) | One split as in the paper | The paper's single-split result varies by several points across seeds |
| Corrected confidence intervals | Naive interval | Fold scores are not independent; naive intervals are too optimistic |
| Wilcoxon plus Bonferroni | Many uncorrected tests | Controls false positives across multiple comparisons |
| Keep outliers | Remove them | Probably genuine large tumours, not errors |
| PyTorch | scikit-learn `MLPClassifier` | Flexibility for later custom losses, class weights and architectures |
| CSV run logging | MLflow now | Simple and sufficient; MLflow can be added later without changing callers |
| Local CPU, virtual environment | Colab / GPU | Tiny model and data; local workflow keeps Git history clean |
| Tuning with 5 x 2 CV, winners re-checked with 10 x 5 CV | 10 x 5 CV for every trial | About 5 times cheaper per trial; the final check exposes the optimism of the search score |
| Select each method's best observed trial | Use Taguchi's predicted optimum | Same rule for all methods; the prediction is reported separately and failed to beat the best array run |
| Full grid in Experiment A as ground truth | Compare methods only against each other | Allows measuring regret and the rank of the selected configuration |
| Charge each method the original time of every distinct configuration | Shared cache with free hits | Keeps the cost comparison fair although results are cached |

---

## 6. Known limitations and open items

- **Unused config key:** `evaluation.metrics` is not read by the code. `tracking.backend` is now `csv` (the code always logs to CSV; MLflow is not implemented).
- **UCI loader not implemented:** only `source: sklearn` works.
- **Stubs remaining:** `build_baselines` and `run_experiment`.
- **Wilcoxon caveat:** CV scores share training data, so p-values are somewhat optimistic; always report them together with the mean difference.
- **Reference numbers vs your machine.** The Step 5 numbers (seed 42 baseline and the 10-seed spread) come from a reference run; the Step 6 cross-validation numbers come from your own run, and its baseline matched the reference run to four decimals. The report must use your own results (recorded in `runs.csv` and `cv_hidden_neurons.csv`).
- **`runs.csv` contains duplicate `baseline_cv_mean` rows** because the notebook cell was run several times; keep one row per experiment before building report tables.
- **Paper details [verify]:** the paper's reported accuracy, architecture and the 31-input remark were read from the article during planning. Confirm them (and the exact authors, journal and citation details) directly against the PMC page before citing.
- **Observations to paste:** `03_observations.md` and `04_observations.md` hold the written observations for notebooks 03 and 04; paste them into the notebooks' Observations cells.
- **Search experiments, caveats:** accuracy differences between configurations are of the order of the fold noise; Experiment B uses only 2 seeds; Taguchi is one deterministic run; wall-time includes one-off worker start-up (one early grid configuration took 24 s against 3 to 6 s typical), so the number of training runs is the cleaner cost measure.

---

## 7. How to reproduce everything

```powershell
# one-time setup
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt      # or requirements-lock.txt for exact versions

# verify
python sanity_check.py
python -m pytest                                # expects 55 passed

# run the analyses, in order
python -m jupyter notebook notebooks/           # run 01, 02, 03
```

Optional: add `n_jobs: 4` under `evaluation:` in `config.yaml` to run cross-validation on several cores.

---

## 8. Roadmap and mapping to the assignment

| Assignment item | Where it is covered |
|---|---|
| Build and train an ANN classifier | `models.py`, `train.py`, `02_baseline.ipynb` |
| Hyperparameter tuning | Step 6 (width sweep) and Step 7 (Taguchi vs grid vs random vs Optuna in `tuning.py`) |
| Accuracy, precision, recall, F1, confusion matrix, ROC-AUC | `metrics.py`, all notebooks |
| Reproducible experiments | Config, seeds, logging, tests, lock file, README |
| Well-organised, documented code | Repository structure, docstrings, this document |
| Innovation beyond the paper | Rigorous CV evaluation and multi-factor search-method comparison (done); feature selection and recall-oriented analysis (planned) |
| Report and presentation | `reports/` (to be written); figures and tables are already generated |

**Planned next experiments**
1. Recall-oriented learning: class weights and decision-threshold tuning to reduce missed cancers (tuning for accuracy did not lower the false negatives).
2. Feature selection and PCA (motivated by the correlation analysis).
3. Fairly tuned non-ANN baselines with paired tests against the ANN.
4. Optional: explainability (SHAP) and calibration.

---

## 9. Talking points for the Week 13 validation

- **Topic and objective:** reproduce and critically evaluate an ANN breast-cancer classifier, then improve its evaluation and tuning.
- **Reference paper's contribution and limits:** Taguchi-tuned single-layer ANN reaching about 98.8 %; evaluated on one small split.
- **Dataset:** WDBC, 569 samples, 30 features, 37 % malignant; EDA findings in section 3, Step 2.
- **Methodology:** leak-free stratified pipeline, repeated stratified CV, corrected confidence intervals, paired tests.
- **Implementation plan:** the file structure in section 4 and the tested foundation (55 tests).
- **Evaluation strategy:** all required metrics plus false negatives; same folds for all models.
- **Innovation:** evidence that single-split accuracy is fragile (94 % to 99 % across seeds; CV accuracy 97.6 %, with only 20 % of folds reaching the paper's 98.8 %), a statistical test showing that 15 neurons is not special (all widths from 5 to 30 are statistically indistinguishable), and a comparison of Taguchi, grid, random and Optuna search over several factors (learning rate, activation, epochs, regularization) with a full-grid ground truth. Findings: the paper-style default is already near the top of a flat landscape, no tuned model is significantly better, the methods differ mainly in cost, and the Taguchi prediction step did not beat its best array run.
