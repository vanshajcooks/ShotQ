

---

## 1. Problem Statement & Core Concept

**ShotIQ** solves a **binary classification & probability estimation** problem in football (soccer) analytics: **Expected Goals (xG)**.

- **Goal:** Given a shot's spatial coordinates on the pitch and its match context (body part, technique, shot type, play pattern, defensive pressure), predict the probability $P(\text{is\_goal} = 1 \mid X) \in [0, 1]$ that the shot results in a goal.

- **Why Probability Matters More Than Hard Labels:** Goals are rare (~11.1% of all shots). A naive classifier that always predicts "No Goal" gets ~88.9% accuracy. Therefore, ShotIQ is evaluated primarily on **probability ranking** (`ROC-AUC`, `PR-AUC`) and **probability calibration** (`Brier Score`, `Log Loss`) rather than raw accuracy alone.

---

## 2. Step-by-Step Pipeline Architecture

The project is cleanly modularized into `src/` (data, features, ML pipeline, evaluation, explainability, inference), `app/` (4-page Streamlit dashboard), `models/` (serialized artifacts), `outputs/` (plots and reports), and `tests/` (`test_phase1.py`–`test_phase6.py`).

### Step 1: Data Acquisition, Leakage Audit & Group-Aware Splitting

Implemented in [src/data_loader.py](file:///e:/shot_pred/src/data_loader.py) and documented in [dataset_inspection_report.md](file:///e:/shot_pred/outputs/reports/dataset_inspection_report.md).

1. **Source:** Hugging Face dataset `ClementeH/statsbomb-open-data-shots` (StatsBomb Open Data, CC BY-SA 4.0), loaded with `verification_mode="no_checks"`.

2. **Raw Audit Findings:**

   - **88,023 raw rows** across 18 columns, **0 missing values**, and **10 exact duplicate records** (20 rows involved).

   - **Critical Discovery (100% Match-Level Leakage):** The original Hugging Face splits were created by row-level random sampling. As a result, **3,152 / 3,152 (100%)** of validation matches and **3,146 / 3,146 (100%)** of test matches also appeared in the training split. Shots from the same match share game-state, goalkeeper, and tactical context, which inflates metrics artificially.

3. **Zero-Leakage Re-Partitioning:**

   - Deduplicated to **88,013 unique shots** across **3,464 unique matches** (overall goal rate: **11.12%**).

   - Shuffled unique `match_id` values deterministically (`seed=42`) and split **70% / 15% / 15% by match**:

     - **Train (`data/processed/train.parquet`):** 2,425 matches (70.0%) | 61,711 shots | 11.15% goal rate

     - **Validation (`data/processed/val.parquet`):** 520 matches (15.0%) | 13,205 shots | 11.00% goal rate

     - **Test (`data/processed/test.parquet`):** 519 matches (15.0%) | 13,097 shots | 11.06% goal rate

   - Verified with assertions: **0 match overlap** between any pair of splits.

---

### Step 2: Spatial Geometry & Feature Engineering

Implemented in [src/feature_engineering.py](file:///e:/shot_pred/src/feature_engineering.py).

StatsBomb uses a **120 × 80 yard** coordinate system where the attacking goal center is at (120,40) and the goalposts are at (120,36) and (120,44) (8-yard goal width).

Three geometric functions are implemented:

1. **`calculate_distance_to_goal(x, y)`** — Euclidean distance in yards to goal center:

   

distance_to_goal=(120-x)2+(40-y)2

2. **`calculate_angle_to_goal(x, y)`** — Deviation angle in degrees from the central axis (0° = straight in front; higher = wider/tighter angle):

   

angle_to_goal=degrees2|40-y|, (|120-x|,10-6)

3. **`calculate_subtended_goal_angle(x, y)`** — Visible goal-mouth angle subtended by the two posts (120,36) and (120,44) using the vector dot product:

   $$\theta = \arccos\left(\text{clip}\left(\frac{\vec{v}_1 \cdot \vec{v}_2}{\|\vec{v}_1\| \|\vec{v}_2\|}, -1, 1\right)\right)$$

   *(Note: `validate_dataset_geometry` also verifies that the dataset's precomputed `distance_to_goal` and `angle_to_goal` match these formulas within `< 0.01`.)*

---

### Step 3: Leak-Free Preprocessing Pipeline

Implemented in [src/preprocessing.py](file:///e:/shot_pred/src/preprocessing.py).

All models share an identical `scikit-learn` `ColumnTransformer` (`build_preprocessor()`) wrapped inside each model's `Pipeline` so that scalers and encoders are fit **strictly on training data** (zero preprocessing leakage):

| Feature Group | Columns | Transformations |

|---|---|---|

| **Numerical** (2) | `distance_to_goal`, `angle_to_goal` | `SimpleImputer(strategy="median")` → `StandardScaler()` |

| **Categorical** (4) | `shot_body_part_name`, `shot_technique_name`, `shot_type_name`, `play_pattern_name` | `SimpleImputer(strategy="constant", fill_value="Unknown")` → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` |

| **Boolean** (1) | `under_pressure` | `SimpleImputer(strategy="most_frequent")` → `FunctionTransformer(cast_boolean_to_int)` (0/1) |

- **`remainder="drop"`** explicitly excludes:

  - Post-shot outcome leakage (`shot_outcome_name`)

  - Third-party benchmark leakage (`xg_statsbomb` — excluded so ShotIQ is independent)

  - Identifiers/metadata (`player`, `team`, `match_id`, `match_date`, `competition_name`, `season_name`, raw `x`, `y`).

- After one-hot encoding, the 7 raw features expand into **28 transformed features**.

---

### Step 4: Model Training, Selection & Held-Out Test Evaluation

Implemented in [src/train.py](file:///e:/shot_pred/src/train.py) and [src/evaluate.py](file:///e:/shot_pred/src/evaluate.py), with results saved in [models/model_metrics.json](file:///e:/shot_pred/models/model_metrics.json).

Four diverse `scikit-learn` classifiers were trained on the 61,711 training shots (`random_state=42`):

1. **Logistic Regression** (`C=1.0, max_iter=1000`) — Linear log-odds baseline.

2. **Decision Tree** (`max_depth=6, min_samples_leaf=50`) — Interpretable single tree.

3. **Random Forest** (`n_estimators=150, max_depth=12, min_samples_leaf=30`) — Bagging ensemble.

4. **Gradient Boosting** (`n_estimators=150, max_depth=4, learning_rate=0.05, min_samples_leaf=20`) — Sequential boosting ensemble.

#### Validation Set Benchmark (13,205 Shots / 520 Unseen Matches)

| Model | ROC-AUC | PR-AUC | Brier Score (↓) | Log Loss (↓) | Accuracy | F1 | Train Time |

|---|---|---|---|---|---|---|---|

| **Gradient Boosting (Selected)** | **0.8068** | **0.4286** | **0.0789** | **0.2753** | 90.15% | 0.2994 | 9.53s |

| Logistic Regression | 0.8014 | 0.4164 | 0.0801 | 0.2800 | 90.03% | 0.2565 | 0.27s |

| Random Forest | 0.7982 | 0.4145 | 0.0811 | 0.2838 | 89.72% | 0.1820 | 0.54s |

| Decision Tree | 0.7824 | 0.3689 | 0.0814 | 0.2845 | 90.00% | 0.2763 | 0.22s |

#### Final Held-Out Test Evaluation (13,097 Shots / 519 Matches — Evaluated Once)

- **ROC-AUC:** `0.8060`

- **PR-AUC:** `0.4166` (vs. `0.1106` no-skill baseline)

- **Brier Score:** `0.0800`

- **Log Loss:** `0.2776`

- **Accuracy (0.50 threshold):** `90.00%` (Precision: `0.6700`, Recall: `0.1878`, F1: `0.2934`)

- **Confusion Matrix:** `TN = 11,515`, `FP = 134`, `FN = 1,176`, `TP = 272`

*Why is Recall `0.1878` at threshold `0.50`?* Because in football, most shots have xG between `0.03` and `0.30` (even good chances are ~20–35% to score). Hard-thresholding at `0.50` only flags penalties and tap-ins as "Goal". That is why xG is used as a **continuous probability**, not a binary `0/1` label.

Serialized outputs: [models/best_model.joblib](file:///e:/shot_pred/models/best_model.joblib) and [models/all_models.joblib](file:///e:/shot_pred/models/all_models.joblib).

---

### Step 5: Model Explainability

Implemented in [src/explainability.py](file:///e:/shot_pred/src/explainability.py), saving [models/explainability_data.json](file:///e:/shot_pred/models/explainability_data.json) and diagnostic plots in `outputs/plots/`.

Three complementary explainability methods are used:

1. **Permutation Importance (Model-Agnostic, on Validation Set, `n_repeats=5`):** Measures the mean drop in Validation ROC-AUC when each raw feature column is randomly shuffled:

   - `distance_to_goal`: **0.2787** (±0.0049) — overwhelmingly the #1 driver

   - `shot_body_part_name`: **0.0306** (±0.0025)

   - `shot_technique_name`: **0.0149** (±0.0009)

   - `shot_type_name`: **0.0128** (±0.0010)

   - `angle_to_goal`: **0.0113** (±0.0019)

   - `play_pattern_name`: **0.0066** (±0.0009)

   - `under_pressure`: **0.0035** (±0.0004)

2. **Gradient Boosting Feature Importance (MDI):** `distance_to_goal` accounts for **53.7%** of split impurity reduction, followed by `shot_type_name_Penalty` (**11.3%**), `shot_type_name_Open Play` (**9.9%**), `shot_body_part_name_Head` (**8.8%**), and `angle_to_goal` (**5.0%**).

3. **Logistic Regression Log-Odds Coefficients:** Shows directionality—e.g. `distance_to_goal` (`-1.58`), `shot_body_part_name_Head` (`-0.90`), `under_pressure` (`-0.25`), and `angle_to_goal` (`-0.20`) all decrease goal odds, while `shot_technique_name_Lob` (`+1.34`) and `shot_technique_name_Diving Header` (`+0.88`) increase log-odds relative to other techniques.

---

### Step 6: Inference Engine & 4-Page Streamlit Dashboard

- **Inference Engine ([src/predict.py](file:///e:/shot_pred/src/predict.py)):**

  - `format_shot_input(x, y, ...)` converts raw pitch coordinates `(x, y)` into `distance_to_goal` and `angle_to_goal` and builds a 1-row `DataFrame` matching `FEATURE_COLS`.

  - `predict_shot_probability(model, input_df)` calls `predict_proba` to return xG.

  - `interpret_shot_quality(...)` maps xG into 5 tiers (`Elite Opportunity >= 60%`, `High-Quality >= 30%`, `Good >= 15%`, `Standard >= 7%`, `Low Probability < 7%`) and generates human-readable tactical bullet points.

- **Dashboard (`python run.py` → [app/Home.py](file:///e:/shot_pred/app/Home.py) + [app/ui_utils.py](file:///e:/shot_pred/app/ui_utils.py)):**

  1. **Overview ([app/Home.py](file:///e:/shot_pred/app/Home.py)):** Competition/Season/Team filters, 5 KPI cards, Goal vs. Non-Goal donut chart, shot outcome breakdown, and competition conversion rates.

  2. **Shot Analysis ([app/pages/1_Shot_Analysis.py](file:///e:/shot_pred/app/pages/1_Shot_Analysis.py)):** Interactive `mplsoccer` half-pitch shot map, KDE spatial density heatmap, distance/angle conversion curves, and body-part/technique charts.

  3. **Model Evaluation ([app/pages/2_Model_Evaluation.py](file:///e:/shot_pred/app/pages/2_Model_Evaluation.py)):** Validation benchmark table, ROC/PR/calibration curves, test confusion matrix, permutation importance, and LR weights.

  4. **Shot Predictor ([app/pages/3_Shot_Predictor.py](file:///e:/shot_pred/app/pages/3_Shot_Predictor.py)):** Quick scenario pills (`Custom`, `Penalty Spot`, `6-Yard Box`, `Edge of Box`, `Wide Angle`, `Long Range`), `(x, y)` coordinate sliders, match-context dropdowns, live pitch geometry overlay, xG hero card, and 4-model consensus comparison.

---

## 3. Testing & Verification

The `tests/` directory contains 6 phase-based test suites (`test_phase1.py` through `test_phase6.py`) covering data loading & zero-overlap splits, trigonometry & geometry, preprocessing & pipeline fitting, model serialization & metrics, explainability JSON, and end-to-end inference edge cases (e.g., goal-line shots where `x = 120`).

---

## 4. Key Talking Points for Lab Evaluation & Presentation Q&A

1. **What was your biggest data engineering contribution?**

   Discovering and fixing **100% match-level data leakage** in the public Hugging Face splits by deduplicating and re-splitting strictly by `match_id` (`70/15/15`).

2. **Why did you choose Gradient Boosting over Logistic Regression?**

   Gradient Boosting achieved the best **ROC-AUC (0.8068 vs 0.8014)**, **PR-AUC (0.4286 vs 0.4164)**, and **Brier Score (0.0789 vs 0.0801)** on validation, capturing non-linear interactions (like distance × angle × body part) while staying well-calibrated.

3. **Why did you exclude `xg_statsbomb` and `shot_outcome_name`?**

   `shot_outcome_name` is post-shot target leakage, and `xg_statsbomb` is a third-party model's output—excluding both ensures ShotIQ learns purely from pre-shot geometry and context.

4. **Why is accuracy 90% even though recall is ~19%?**

   Class imbalance (~11.1% goals). Because most shots have xG < 0.50, a 0.50 classification cutoff misses many valid goals; in football analytics, the **continuous calibrated probability (xG)**—validated via Brier Score (`0.0800`) and reliability curves—is the actual output of interest.

5. **What are the main limitations? (From [MODEL_CARD.md](file:///e:/shot_pred/MODEL_CARD.md))**

   No freeze-frame defender/goalkeeper coordinates in the dataset, so goalkeeper positioning and shot-blocking density aren't modeled directly.

