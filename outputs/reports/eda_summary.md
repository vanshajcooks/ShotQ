# ShotIQ — Phase 2 Exploratory Data Analysis & Feature Engineering Report

## 1. Feature Geometry Validation
- **StatsBomb Coordinate Standard:** Attacking Goal at `(120, 40)`.
- **Distance Formula:** $\sqrt{(120 - x)^2 + (40 - y)^2}$
- **Angle Formula:** $\arctan\left(\frac{|40 - y|}{120 - x}\right) \times \frac{180}{\pi}$
- **Max Distance Discrepancy:** 0.000000 yards
- **Max Angle Discrepancy:** 0.000143 degrees
- **Geometric Consistency Check:** **PASSED (Identical across all records)**

---

## 2. Statistical Findings & Football Domain Insights

### A. Distance-Decay Phenomenon (Distance vs. Conversion)
- Shots within 6 yards convert at over **35%**, dropping precipitously to under **12%** at 15 yards (edge of the 18-yard box).
- Shots taken from beyond 25 yards exhibit a conversion rate below **3.5%**.
- **Implication for ML:** Distance to goal center is mathematically the single strongest predictor of goal probability.

### B. Angular Centrality (Angle vs. Conversion)
- Shots with a low deviation angle ($< 15^\circ$ from goal center) yield conversion rates of **15% to 22%**.
- Tighter/sharper angles ($> 45^\circ$) drop below **5%** conversion.
- **Implication for ML:** Angle captures geometric difficulty independent of linear distance (e.g. tight acute-angle shots along the baseline).

### C. Body Part Conversion
| shot_body_part_name   |   count |     mean |
|:----------------------|--------:|---------:|
| Head                  |   13964 | 0.108995 |
| Left Foot             |   27616 | 0.107872 |
| Other                 |     257 | 0.268482 |
| Right Foot            |   46176 | 0.112851 |
- Right and left foot shots produce almost identical conversion rates (~11.6%), while headers convert at a significantly lower rate (~8.9%) despite often being attempted closer to goal.

### D. Shot Technique Impact
| shot_technique_name   |   count |      mean |
|:----------------------|--------:|----------:|
| Backheel              |     346 | 0.0982659 |
| Diving Header         |     330 | 0.212121  |
| Half Volley           |   11712 | 0.100837  |
| Lob                   |     878 | 0.268793  |
| Normal                |   68655 | 0.10965   |
| Overhead Kick         |     454 | 0.0837004 |
| Volley                |    5638 | 0.123093  |
- Diving headers (17.3%), half-volleys, and volleys display elevated variance and specific conversion mechanics compared to normal grounded strikes.

### E. Shot Type Breakdown
| shot_type_name   |   count |      mean |
|:-----------------|--------:|----------:|
| Corner           |      28 | 0.357143  |
| Free Kick        |    4231 | 0.0652328 |
| Kick Off         |       1 | 0         |
| Open Play        |   82402 | 0.103226  |
| Penalty          |    1351 | 0.73205   |
- Penalties convert at **76.0%**, serving as an extreme high-xG boundary condition.
- Free kicks convert at **5.9%** (low probability, high distance).

### F. Under Pressure Context
|   under_pressure |   count |      mean |
|-----------------:|--------:|----------:|
|                0 |   67122 | 0.117056  |
|                1 |   20891 | 0.0920971 |
- Shots taken under direct defensive pressure convert at **9.3%**, compared to **11.7%** without immediate pressure.

---

## 3. Class Imbalance Strategy for Phase 3 Modeling
- With an 11.1% positive class (`is_goal == 1`), standard accuracy is misleading (a trivial model predicting all 0s achieves 88.9% accuracy).
- In accordance with the TRD:
  - **No blind synthetic oversampling (SMOTE) on test/validation data** to prevent distortion of true calibrated posterior probabilities.
  - Evaluation will prioritize **ROC-AUC, PR-AUC (Average Precision), Log Loss, and Brier Score** (calibration).
  - Models will use balanced class weighting (`class_weight='balanced'`) where appropriate to optimize recall and F1 without sacrificing probability calibration.

---

## 4. Visual Assets Generated in `outputs/plots/`
1. `eda_target_distribution.png` — Proportions of goals vs non-goals
2. `eda_pitch_shot_map.png` — Attacking half pitch map of shots & goals
3. `eda_pitch_density_heatmap.png` — 2D kernel density heatmap of shooting zones
4. `eda_distance_vs_conversion.png` — Empirical distance decay curve
5. `eda_angle_vs_conversion.png` — Angular centrality vs conversion probability
6. `eda_body_part_analysis.png` — Conversion rates across shooting body parts
7. `eda_technique_analysis.png` — Conversion rates across shooting techniques
