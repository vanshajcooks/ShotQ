# ShotIQ — Phase 3 Machine Learning Model Development & Evaluation Report

## 1. Executive Summary
Four binary classification models were developed and systematically evaluated on zero-leakage, match-group-aware partitions:
1. **Logistic Regression** (Linear baseline)
2. **Decision Tree Classifier** (Single interpretable tree)
3. **Random Forest Classifier** (Ensemble bagging)
4. **Gradient Boosting Classifier** (Ensemble boosting)

**Selected Champion Model:** `Gradient Boosting`
- **Validation ROC-AUC:** 0.8068
- **Validation PR-AUC:** 0.4286
- **Validation Brier Score:** 0.0789
- **Held-Out Test ROC-AUC:** 0.8060
- **Held-Out Test Brier Score:** 0.0800

---

## 2. Validation Set Model Comparison (Zero Match-Leakage)
Evaluated across 13,205 validation shots originating strictly from matches unseen during training.

| Model | ROC-AUC | PR-AUC | Brier Score | Log Loss | Accuracy | F1 Score | Train Time |
|---|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.8014 | 0.4164 | 0.0801 | 0.2800 | 0.9003 | 0.2565 | 1.28s |
| **Decision Tree** | 0.7824 | 0.3689 | 0.0814 | 0.2845 | 0.9000 | 0.2763 | 0.20s |
| **Random Forest** | 0.7982 | 0.4145 | 0.0811 | 0.2838 | 0.8972 | 0.1820 | 0.67s |
| **Gradient Boosting** | 0.8068 | 0.4286 | 0.0789 | 0.2753 | 0.9015 | 0.2994 | 11.47s |

> **Domain Observations:**
> - **Gradient Boosting Classifier** achieved the highest overall discriminative performance (ROC-AUC: **0.8068**) and the lowest probability error (Brier Score: **0.0789**), effectively capturing subtle interactions between shot angle, distance, and shooting technique.
> - **Logistic Regression** performed remarkably well (ROC-AUC: **0.8014**), confirming that distance and angle provide a very strong log-odds foundation.
> - **Decision Tree** (depth=6) serves as a transparent white-box model with clear split logic, achieving **0.7824** ROC-AUC.
> - **Random Forest** achieved **0.7982** ROC-AUC with low variance.

---

## 3. Final Held-Out Test Evaluation (Gradient Boosting)
Evaluated once on the 13,097 held-out test shots to confirm true generalization capability.

| Evaluation Metric | Test Score | Description |
|---|---|---|
| **ROC-AUC** | **0.8060** | Area under the Receiver Operating Characteristic curve |
| **PR-AUC (Avg Precision)** | **0.4166** | Area under the Precision-Recall curve (Baseline = 11.1%) |
| **Brier Score** | **0.0800** | Mean squared difference between predicted xG and actual outcome (Lower = Better) |
| **Log Loss** | **0.2776** | Cross-entropy loss of predicted probability distribution |
| **Accuracy** | **0.9000** | Overall classification accuracy at 0.50 decision threshold |
| **Precision** | **0.6700** | Positive predictive value for goal events |
| **Recall** | **0.1878** | Sensitivity / goal detection rate at 0.50 threshold |
| **F1 Score** | **0.2934** | Harmonic mean of precision and recall |

### Confusion Matrix (Test Set, Threshold = 0.50)
- **True Negatives (Correct Non-Goals):** 11,515
- **False Positives (Incorrect Goal Predictions):** 134
- **False Negatives (Missed Goals):** 1,176
- **True Positives (Correct Goal Predictions):** 272

---

## 4. Visual Artifacts Generated in `outputs/plots/`
1. `roc_curves_comparison.png` — Overlaid ROC curves showing True Positive vs False Positive trade-offs.
2. `pr_curves_comparison.png` — Precision-Recall curves highlighting performance on the imbalanced 11.1% goal class.
3. `calibration_curves_comparison.png` — Reliability diagrams showing empirical calibration against the ideal diagonal.
4. `model_comparison_metrics.png` — Multi-metric bar chart comparing ROC-AUC, PR-AUC, and Brier Score.
5. `confusion_matrix_best_model.png` — Visual confusion matrix for the final selected model.

---

## 5. Serialized Pipelines in `models/`
- `models/best_model.joblib`: Complete end-to-end production pipeline (ColumnTransformer + GradientBoostingClassifier).
- `models/all_models.joblib`: Dictionary containing all 4 fitted Scikit-learn pipelines.
- `models/model_metrics.json`: Machine-readable performance metrics.
