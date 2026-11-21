# ShotIQ — Presentation Deck & Defense Outline

**Football Shot Goal Probability Prediction Using Machine Learning (xG Approach)**  
*College Project Presentation & Technical Defense*  
*Theme: Dark Sports Analytics*

---

## Slide 1: Title Slide
### ⚽ ShotIQ: Football Shot Goal Probability Prediction
**Subtitle:** Understand Every Shot. Predict Every Opportunity.  
- **ML Task:** Supervised Binary Classification & Probability Calibration  
- **Technology Stack:** Python, Scikit-learn, Streamlit, Pandas, NumPy, Plotly, mplsoccer, Joblib  
- **Dataset:** StatsBomb Open Data (88,013 Cleaned Records, 3,464 Matches)  
- **Key Metric:** Champion Gradient Boosting Test ROC-AUC: **0.8060** | Brier Score: **0.0800**

---

## Slide 2: Problem Formulation — What is Expected Goals (xG)?
- **The Core Problem:** Traditional football statistics (shots on goal) treat all attempts identically: a 35-yard desperate strike is counted the same as a 2-yard tap-in.
- **The Solution (xG):** Estimates the historical conditional probability $P(\text{Goal} = 1 \mid \mathbf{x}) \in [0, 1]$ based on spatial, biomechanical, and contextual characteristics.
- **Key Challenges:**
  - **Severe Class Imbalance:** Only ~11.1% of shots result in goals (a dummy model predicting all zeros gets 88.9% accuracy).
  - **Probability Truthfulness:** Models must produce well-calibrated probabilities, not just binary classifications.

---

## Slide 3: The Critical Discovery — Data Leakage in Default Splits
- **Audit Finding:** The raw Hugging Face dataset partitions (`ClementeH/statsbomb-open-data-shots`) had **100% match overlap** between training, validation, and testing sets!
  - Train: 3,464 matches (100% of dataset).
  - Validation: 3,152 matches (all in Train).
  - Test: 3,146 matches (all in Train).
- **The Danger:** Random row-level splitting leaks match context, team tactics, and opposition defensive setups between train and test sets, invalidating real-world testing.
- **The ShotIQ Solution:** Deduplicated records and performed **group-aware partitioning on `match_id`**:
  - **Zero match leakage:** No match appears in more than one partition.

---

## Slide 4: Group-Aware Partitioning Summary
| Split | Unique Matches | Match % | Total Shots | Row % | Goal Conversion Rate |
|---|---|---|---|---|---|
| **Training** | 2,425 | 70.0% | 61,711 | 70.1% | 11.15% |
| **Validation** | 520 | 15.0% | 13,205 | 15.0% | 11.00% |
| **Held-Out Test** | 519 | 14.9% | 13,097 | 14.9% | 11.06% |
| **Total Cleaned** | **3,464** | **100.0%** | **88,013** | **100.0%** | **11.12%** |

*Verified Overlap: Train ∩ Val = 0, Train ∩ Test = 0, Val ∩ Test = 0.*

---

## Slide 5: Feature Engineering & Pitch Geometry (120 × 80)
- **StatsBomb Pitch Standards:** Attacking goal centered at $(120, 40)$, goalposts at $(120, 36)$ and $(120, 44)$ (8 yards wide).
- **Euclidean Distance Formula:**
  $$d = \sqrt{(120 - x)^2 + (40 - y)^2}$$
- **Angular Deviation Formula:**
  $$\theta = \arctan\left(\frac{|40 - y|}{\max(|120 - x|, 10^{-6})}\right) \times \frac{180}{\pi}$$
- **Geometric Verification:** Re-computed trigonometry matches dataset ground truth with a max discrepancy of $< 0.0001^\circ$ across all 88,013 records.

---

## Slide 6: Production Preprocessing Pipeline
- **Scikit-learn `ColumnTransformer` Architecture:**
  - **Numerical Features** (`distance_to_goal`, `angle_to_goal`): Median Imputer + `StandardScaler()`.
  - **Categorical Features** (`shot_body_part_name`, `shot_technique_name`, `shot_type_name`, `play_pattern_name`): Missing Imputer (`"Unknown"`) + `OneHotEncoder(handle_unknown="ignore")`.
  - **Boolean Feature** (`under_pressure`): Integer casting ($0$ or $1$).
- **Strict Leakage Prevention:** Preprocessor is fitted strictly on the training partition only; validation and test sets are transformed without fitting.
- **Output:** Standardized **28-dimensional design matrix**.

---

## Slide 7: Model Comparison & Validation Benchmark
Evaluated on 13,205 unseen validation shots across matches never seen during training:

| Model | Architecture | ROC-AUC | PR-AUC | Brier Score (↓) | Log Loss (↓) | F1 Score | Train Time |
|---|---|---|---|---|---|---|---|
| **Gradient Boosting** ⭐ | Ensemble Boosting (150 trees) | **0.8068** | **0.4286** | **0.0789** | **0.2753** | **0.2994** | 9.53s |
| **Logistic Regression** | Linear / Convex baseline | 0.8014 | 0.4164 | 0.0801 | 0.2800 | 0.2565 | **0.26s** |
| **Random Forest** | Ensemble Bagging (150 trees) | 0.7982 | 0.4145 | 0.0811 | 0.2838 | 0.1820 | 0.54s |
| **Decision Tree** | Regularized tree (depth=6) | 0.7824 | 0.3689 | 0.0814 | 0.2845 | 0.2763 | 0.22s |

---

## Slide 8: Champion Model Final Evaluation (Held-Out Test Set)
Evaluated **strictly once** on the 13,097 held-out test shots:
- **ROC-AUC:** **0.8060** (Discriminates goals vs non-goals over 80.6% of the time).
- **PR-AUC:** **0.4166** (Nearly **4x higher** than the 11.06% random chance baseline).
- **Brier Score:** **0.0800** (Exceptional probability calibration).
- **Classification Accuracy:** **90.00%** (at default 0.50 threshold).
- **Confusion Matrix:** True Negatives: 11,515 | False Positives: 134 | False Negatives: 1,176 | True Positives: 272.

---

## Slide 9: Model Explainability — What Drives Goal Probability?
- **Permutation Importance (ROC-AUC drop when feature is shuffled):**
  1. `distance_to_goal`: **-0.2787 drop** (The undisputed #1 predictor; without distance, model collapses to random chance).
  2. `shot_body_part_name`: **-0.0306 drop** (Foot vs Header mechanics).
  3. `shot_technique_name`: **-0.0149 drop** (Volley / Half-Volley / Lob vs Normal).
  4. `shot_type_name`: **-0.0128 drop** (Penalty kick baseline).
  5. `angle_to_goal`: **-0.0113 drop** (Corridor narrowing).
- **Logistic Regression Coefficients:**
  - $\beta_{\text{distance}} = -1.583$ (Exponential distance decay).
  - $\beta_{\text{angle}} = -0.710$ (Acute angle penalty).
  - $\beta_{\text{head}} = -0.897$ (The "header discount" vs feet).

---

## Slide 10: Probability Calibration & Reliability
- **Why Calibration Matters for xG:** An xG output of $0.20$ must correspond to an actual goal 20% of the time.
- **Reliability Diagram:** ShotIQ's predicted probability curve closely tracks the perfect $45^\circ$ diagonal across all 10 bins.
- **Brier Score (0.0800):** Validates that predicted probabilities reflect true long-term goal frequencies without overconfident distortions.

---

## Slide 11: Application Architecture & Streamlit Dashboard
Built with a dark sports analytics UI (`#0E1117`, card background `#161B22`, pitch green `#00FF87`):
- **Page 1: Overview (`Home.py`):** Interactive KPIs, competition filters, goal donut chart, outcome breakdown.
- **Page 2: Shot Analysis:** `mplsoccer` attacking pitch map, 2D density danger zones, distance & angle empirical decay curves.
- **Page 3: Model Evaluation:** Comprehensive model benchmark table, diagnostic curves (ROC, PR, Calibration, Confusion Matrix), feature importances.
- **Page 4: Shot Predictor:** Interactive pitch coordinate selection, live goal trajectory line & angle cone, live xG probability gauge, qualitative difficulty tier, tactical explanations, and multi-model consensus comparison.

---

## Slide 12: Automated Verification & Testing Suite
- **28 Automated Unit & Integration Tests** across 6 test modules:
  - `tests/test_phase1.py` (6 tests): Data loading, row counts, zero match leakage.
  - `tests/test_phase2.py` (6 tests): Landmark trigonometry, geometry consistency, ColumnTransformer integrity.
  - `tests/test_phase3.py` (6 tests): Probability bounds in $[0, 1]$, physical football sanity checks.
  - `tests/test_phase4.py` (5 tests): Explainability data, coefficient signs, permutation importances.
  - `tests/test_phase5.py` (5 tests): Dashboard pages compilation, caching loaders, inference engine.
  - `tests/test_phase6.py` (5 tests): Missing input imputation, alien category resilience, extreme pitch boundary stress tests.
- **100% Passing Test Rate:** Run via `pytest` or `python tests/test_phase*.py`.

---

## Slide 13: Summary & Football Domain Takeaways
1. **Match-level leakage is real:** Always audit group identifiers in sports event datasets.
2. **Distance & angle reign supreme:** Spatial proximity and visible angle account for over 60% of shot quality.
3. **Boosting edges linear models:** Gradient Boosting captures subtle interactions between shooting technique and defensive pressure.
4. **Calibration over blind oversampling:** Avoiding SMOTE preserved the natural 11.1% prior and delivered a 0.0800 Brier score.
5. **Practical Utility:** ShotIQ offers an end-to-end framework suitable for match analysts, scouts, coaches, and sports journalists.

---

## Slide 14: Q&A / Technical Defense
*Thank you! Open for questions regarding:*
- The match-group leakage audit methodology.
- Why accuracy is misleading for xG and why Brier score was chosen.
- Scikit-learn pipeline serialization and live Streamlit deployment.
