# ShotIQ — Phase 4 Model Explainability & Interpretability Report

## 1. Executive Summary
This report analyzes the mechanical decision rules learned by the machine learning models. We examine:
1. **Logistic Regression Weights:** Directly interpretable log-odds and odds multipliers.
2. **Gradient Boosting Feature Importance:** Tree-based split dominance (% MDI).
3. **Permutation Importance:** Model-agnostic validation performance loss when feature information is destroyed.

---

## 2. Permutation Importance (Validation Set Impact)
Permutation importance measures how much the validation ROC-AUC collapses when a feature is randomly permuted.

| feature             |   importance_mean |   importance_std |
|:--------------------|------------------:|-----------------:|
| distance_to_goal    |        0.278738   |      0.00493236  |
| shot_body_part_name |        0.0305745  |      0.00254615  |
| shot_technique_name |        0.0149056  |      0.000859853 |
| shot_type_name      |        0.0127714  |      0.0010148   |
| angle_to_goal       |        0.0113284  |      0.00190266  |
| play_pattern_name   |        0.00656862 |      0.000896611 |
| under_pressure      |        0.00350641 |      0.000371155 |

### Key Football Takeaways:
- **`distance_to_goal` is the undisputed #1 predictor:** Permuting distance drops validation ROC-AUC by **0.2787**, causing the model to collapse toward random guessing. Distance dictates goalkeeper reaction window and trajectory error.
- **`shot_body_part_name` is #2:** Body part choice accounts for a **0.0306** drop in AUC. Striking with feet vs head fundamentally alters shot velocity and accuracy.
- **`shot_technique_name` & `shot_type_name`:** Account for special context (penalties, volleys, lobs).
- **`angle_to_goal`:** Represents shooting corridor width and angle deviation.
- **`under_pressure`:** Reflects defensive interference.

---

## 3. Logistic Regression Coefficients (Log-Odds Impact)

| feature                           |   coefficient |   odds_ratio |
|:----------------------------------|--------------:|-------------:|
| shot_type_name_Corner             |      3.03513  |    20.8037   |
| shot_type_name_Open Play          |     -2.21132  |     0.109556 |
| distance_to_goal                  |     -1.58284  |     0.205391 |
| shot_technique_name_Lob           |      1.33575  |     3.80283  |
| shot_technique_name_Backheel      |     -1.15943  |     0.313666 |
| shot_type_name_Free Kick          |     -1.02304  |     0.3595   |
| shot_body_part_name_Head          |     -0.897406 |     0.407626 |
| shot_technique_name_Diving Header |      0.875636 |     2.4004   |
| shot_technique_name_Overhead Kick |     -0.763587 |     0.465992 |
| shot_body_part_name_Right Foot    |      0.414931 |     1.51427  |

### Football Interpretation of Learned Weights:
1. **Distance to Goal ($\beta = -1.583$):**
   - Negative coefficient: each standard deviation increase in distance drastically reduces the log-odds of a goal.
2. **Angle to Goal ($\beta = -0.200$):**
   - Negative coefficient: wider shooting angles (sharper deviation) reduce the visible goal area between the posts, depressing conversion odds.
3. **Header Discount (`shot_body_part_name_Head`, $\beta = -0.897$):**
   - The negative weight quantifies the well-known football phenomenon: headers travel slower and have lower directional precision than foot shots from the exact same location.
4. **Technique Adjustments:**
   - Volleys and diving headers carry distinct risk-reward profiles reflected in their learned weights.

---

## 4. Tree Feature Importance (Gradient Boosting)

| feature                       |   importance |
|:------------------------------|-------------:|
| distance_to_goal              |    0.537144  |
| shot_type_name_Penalty        |    0.113041  |
| shot_type_name_Open Play      |    0.0994325 |
| shot_body_part_name_Head      |    0.0881535 |
| angle_to_goal                 |    0.0500074 |
| play_pattern_name_From Corner |    0.0311267 |
| shot_technique_name_Normal    |    0.0208926 |
| shot_technique_name_Lob       |    0.0170621 |
| under_pressure                |    0.0162696 |
| play_pattern_name_Other       |    0.0069608 |

- Distance to goal commands **53.7%** of total impurity reduction.
- Penalties (`shot_type_name_Penalty`) represent **11.3%** of impurity reduction due to their near-deterministic scoring rate (~76%).

---

## 5. Artifacts Generated in `outputs/plots/`
1. `explainability_logistic_regression_coefficients.png` — Visualized positive and negative log-odds bars.
2. `explainability_tree_feature_importance.png` — Relative MDI feature rankings for the champion model.
3. `explainability_permutation_importance.png` — Validation ROC-AUC drop error bars.
4. `explainability_calibration_analysis.png` — Reliability curve + probability distribution histogram.
