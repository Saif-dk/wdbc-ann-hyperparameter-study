# Model card: wdbc-classifier

*Research demonstration. Not a medical device and not validated for clinical use.*

## Model details
- **Type:** Logistic regression (L2) on standardized inputs (C = 1.0), fitted on all 569 patients of the Wisconsin Diagnostic Breast Cancer data set.
- **Output:** probability that the nucleus measurements come from a **malignant** tumour (positive class).
- **How it was chosen:** nested cross-validation of four candidates (logistic regression, SVM, paper-style ANN, tuned ANN) and a selection rule fixed before the results (fingerprint `2369fc32c3e0`). Outcome of the rule: Best mean accuracy: svm (0.9786); best mean recall: ann_paper (0.9603). Significance threshold per comparison: 0.0167 (alpha 0.05 / 3). Tied on accuracy with svm: ann_paper, ann_tuned, logreg, svm. Passing the recall guard: ann_paper, ann_tuned, logreg, svm. Eligible: ann_paper, ann_tuned, logreg, svm. Tie-breakers (simplicity tier, then Brier score, then missed cancers) select: logreg.
- **Trained:** 2026-12-10. Regularization chosen by inner 5-fold cross-validated **log loss** over 9 configurations: {'C': 1.0}. The accuracy criterion used in the nested cross-validation would have chosen {'C': 0.1} (log-loss criterion: {'C': 1.0}).

## Intended use and limits
- **Intended use:** demonstration of a validated modelling pipeline on a public benchmark; a second-reader style risk score from 30 nucleus measurements of a fine-needle aspirate.
- **Not intended for:** clinical decisions, other tumour types, other measurement protocols, or patients outside the data's population.
- **Inputs:** 30 numeric features (mean, standard error and worst value of ten nucleus measurements), computed from digitized images. Values outside the training range are flagged in the interface.

## Performance (nested cross-validation, 50 outer test folds, default threshold 0.5)
| metric | value |
|---|---|
| accuracy | 97.75% (corrected 95 % interval 96.3% to 99.2%) |
| recall (malignant caught) | 95.55% |
| ROC-AUC | 0.9953 |
| Brier score | 0.0205 |
| missed cancers per test fold (about 21 malignant) | 0.94 |

Nested accuracy of the candidates: ann_paper 97.61%, ann_tuned 97.58%, logreg 97.75%, svm 97.86%. The estimates come from one data set and are not external validation.

## Final configuration, cross-validated (same 50 folds; slightly optimistic because the regularization was tuned on all data)
| metric | value |
|---|---|
| accuracy | 97.72% |
| recall | 95.93% |
| missed cancers per fold / false alarms per fold | 0.86 / 0.44 |
| Brier score / log loss | 0.0197 / 0.0759 |
| calibration slope (1 = calibrated) / expected calibration error | 1.13 / 0.015 |

## Operating points (threshold depends on how costly a missed cancer is)
One missed cancer is treated as equal to *ratio* false alarms. Out-of-fold results of the final configuration per test fold (about 57 patients):

| cost ratio | threshold | missed cancers | false alarms | recall |
|---|---|---|---|---|
| 1 | 0.485 | 0.76 | 0.44 | 96.4% |
| 5 | 0.425 | 0.66 | 0.62 | 96.9% |
| 10 | 0.055 | 0.18 | 4.80 | 99.2% |
| 20 | 0.040 | 0.12 | 5.48 | 99.4% |

The interface starts with ratio 5 (threshold 0.425). **This default is a placeholder, not a clinical recommendation:** the cost ratio must come from clinicians. Thresholds were chosen on the same out-of-fold predictions that give these numbers, so the numbers are somewhat optimistic.

## Known failure cases
Four malignant patients in the data (rows 40, 73, 135, 297) are misclassified by every model tested (logistic regression, SVM, random forest, gradient boosting, ANN): their measurements look benign. No threshold within reason recovers all of them. Expect missed cancers of this kind.

## Explanations
The model is linear in the standardized features: the interface shows each feature's exact contribution to the log-odds relative to the average training patient. Contributions describe how the model uses the features, not causes; many features are strongly correlated (radius, perimeter, area), so credit is shared among them.

## Reproduction
`python scripts/register_final_model.py` (after notebook 10) rebuilds the model, the operating points and this card from `config.yaml`; every experiment is documented in `docs/PROJECT_DOCUMENTATION.md`.
