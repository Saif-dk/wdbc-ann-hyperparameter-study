# Data

Dataset: Breast Cancer Wisconsin (Diagnostic), UCI ML Repository (ID 17).
https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic

- 569 samples, 30 numeric features (mean, standard error, worst of 10 nucleus measurements)
- Target: diagnosis (M = malignant, B = benign); 212 M / 357 B
- No missing values. The ID column must NOT be used as a feature.

## How to obtain
Option A: download from the UCI page above and place the file in this folder.
Option B: `sklearn.datasets.load_breast_cancer` (same data, already cleaned).
<!-- TODO: state which option the code uses -->

Data files are git-ignored; only this README is versioned.
