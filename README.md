# Breast Cancer Classification with an ANN (WDBC)

Course project based on: Rahman et al. (2021), *Artificial neural network with
Taguchi method for robust classification model to improve classification accuracy
of breast cancer*, PeerJ Computer Science 7:e344. https://pmc.ncbi.nlm.nih.gov/articles/PMC7924699/

Dataset: Breast Cancer Wisconsin (Diagnostic), UCI ML Repository.
https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

## Project goals
1. Reproduce the paper's baseline ANN in Python.
2. Critically evaluate its claims (statistical rigor, fair baselines, metrics).
3. Add our own contributions: <!-- TODO: list your 2-3 chosen innovations -->

## Team
<!-- TODO: names -->

## Repository structure
```
config.yaml        all hyperparameters and settings
src/               reusable code (data, models, training, metrics, tuning, utils)
notebooks/         EDA, baseline, experiments
results/           metrics (CSV/JSON) and figures produced by experiments
reports/           final report (PDF) and presentation (PPTX)
data/              dataset (not versioned, see data/README.md)
```

## Installation
```bash
git clone <repo-url>
cd breast-cancer-ann
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running
```bash
# 1. Get the data (see data/README.md)
# 2. Run notebooks in order:
jupyter notebook notebooks/
# 3. (Optional) view tracked experiments
mlflow ui
```
<!-- TODO: add command-line entry points once implemented -->

## Reproducibility
- All randomness is controlled by `seed` in `config.yaml`.
- Splits are stratified; scaling is fitted on training data only.
- Every experiment logs its config and metrics under `results/` (and MLflow).

## Evaluation
Accuracy, Precision, Recall, F1-score, Confusion Matrix, ROC-AUC,
reported as mean ± std over repeated stratified cross-validation.

## References
<!-- TODO: add all papers, dataset, documentation -->
