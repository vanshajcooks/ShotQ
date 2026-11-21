# SHOTIQ: Machine Learning-Driven Football Shot Goal Probability Prediction (xG)

**Final Academic & Technical Project Report**  
**Author / Team:** ShotIQ Analytics Core  
**Technology Stack:** Python, Scikit-learn, Streamlit, Pandas, NumPy, Plotly, mplsoccer, Joblib  
**Dataset:** StatsBomb Open Data (88,013 Cleaned Records, 3,464 Unique Matches)  
**License:** Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)  

---

## Executive Summary
Expected Goals (xG) is the gold standard foundational metric of modern football quantitative analytics. It quantifies the objective scoring probability of a shot event based on historical spatial, biomechanical, and contextual patterns. 

This project develops **ShotIQ**, an end-to-end machine learning system and interactive sports analytics dashboard that estimates shot goal probability. Unlike conventional sports analytics student projects that suffer from undetected data leakage and uncalibrated models, ShotIQ incorporates:
1. **Zero-Leakage Group Partitioning:** Resolves a critical 100% match overlap flaw discovered in the public Hugging Face dataset partitions by enforcing strict group-aware splitting on `match_id` across 3,464 matches (70% Train, 15% Validation, 15% Held-out Test).
2. **Mathematical Coordinate Geometry:** Derives and rigorously validates spatial trigonometry on StatsBomb's 120 × 80 pitch coordinate system, capturing non-linear distance decay and goalmouth angular deviation.
3. **Four Comparative Binary Classifiers:** Evaluates Logistic Regression (linear baseline), Decision Tree (interpretable), Random Forest (bagging ensemble), and Gradient Boosting (boosting champion) under strict cross-validation.
4. **Probability Calibration & Explainability:** Prioritizes probability truthfulness using Brier score and reliability diagrams, complemented by permutation importance and log-odds coefficient analyses.
5. **Interactive Sports Analytics Application:** Implements a 4-page Streamlit platform with real-time coordinate selection, live attacking pitch rendering, and multi-model consensus prediction.

**Key Experimental Benchmark:** The champion **Gradient Boosting Classifier** achieves a held-out Test ROC-AUC of **0.8060**, a PR-AUC of **0.4166** (nearly 4x above the 11.1% random baseline), and an exceptional Brier Score of **0.0800**, establishing production-grade accuracy and calibration without deep learning overhead.

---

# CHAPTER 1 — INTRODUCTION & PROBLEM FORMULATION

### 1.1 Context and Motivation
Traditional football performance metrics—such as raw shots on target or total shot count—are notoriously deceptive. A speculative 35-yard strike counted equally alongside a 3-yard open tap-in, distorting performance evaluation, player scouting, and tactical reviews. To resolve this deficiency, quantitative analysts introduced the **Expected Goals (xG)** framework. By evaluating historical finishing rates across tens of thousands of comparable situations, an xG model assigns each shot event a continuous probability $P(\text{Goal} = 1 \mid \mathbf{x}) \in [0, 1]$.

### 1.2 Mathematical Formulation of the ML Task
The estimation of xG is formulated as a supervised binary classification problem:
$$\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^N, \quad y_i \in \{0, 1\}$$
where:
- $\mathbf{x}_i \in \mathbb{R}^D$ denotes the feature vector representing the spatial, biomechanical, and tactical state of shot $i$.
- $y_i = 1$ denotes a goal scored; $y_i = 0$ denotes a non-goal (saved, off-target, blocked, or woodwork).
- The learning objective is to estimate the posterior probability:
$$f(\mathbf{x}) = \hat{P}(Y = 1 \mid \mathbf{X} = \mathbf{x})$$

### 1.3 Key Technical Challenges
1. **Severe Class Imbalance:** In professional football, approximately **11.1%** of all attempted shots result in a goal (~1:8 ratio). A trivial dummy classifier predicting $0$ achieves 88.9% accuracy but carries zero predictive utility.
2. **Probability Calibration vs Class Discrimination:** In contrast to typical classification problems where only the rank order or thresholded binary label matters, an xG model is primarily consumed as a *continuous probability*. If a model outputs $0.20$, exactly 20 out of 100 such shots must empirically result in a goal. Oversampling techniques (such as SMOTE) distort these underlying posterior probabilities and must not be applied blindly.
3. **Spatial Non-Linearity:** Scoring probability decays exponentially rather than linearly with distance, compounding dramatically when shooting from acute boundary angles.

---

# CHAPTER 2 — DATA ARCHITECTURE, INTEGRITY AUDITS & LEAKAGE-FREE PREPROCESSING

### 2.1 Dataset Source and Schema
Data was acquired from the curated StatsBomb open dataset on Hugging Face: `ClementeH/statsbomb-open-data-shots`. The raw dataset comprises **88,023** records across 18 columns documenting men's and women's top-flight competitions (FIFA World Cup, La Liga, Premier League, FA Women's Super League, UEFA Champions League, etc.).

| Field Name | Type | Processing Role | Description |
|---|---|---|---|
| `match_id` | Integer | Grouping Key | Unique match identifier for group-aware partitioning |
| `x`, `y` | Float | Pitch Coordinates | StatsBomb pitch coordinates ($0 \le x \le 120, 0 \le y \le 80$) |
| `distance_to_goal` | Float | Core Input | Recalculated Euclidean distance to goal center $(120, 40)$ |
| `angle_to_goal` | Float | Core Input | Recalculated angular deviation from central axis |
| `under_pressure` | Boolean | Core Input | Whether the shooter was under active defensive pressure |
| `shot_body_part_name` | Categorical | Core Input | Right Foot, Left Foot, Head, Other |
| `shot_technique_name` | Categorical | Core Input | Normal, Volley, Half Volley, Lob, Diving Header, etc. |
| `shot_type_name` | Categorical | Core Input | Open Play, Free Kick, Penalty, Corner, Kick Off |
| `play_pattern_name` | Categorical | Core Input | Regular Play, From Counter, From Corner, etc. |
| `is_goal` | Binary | **Target Variable** | 1 = Goal, 0 = Non-Goal |
| `shot_outcome_name` | Categorical | **EXCLUDED** | Direct outcome leakage |
| `xg_statsbomb` | Float | **EXCLUDED** | Proprietary reference benchmark (prevent target leakage) |
| `player`, `team` | String | Metadata | Retained for dashboard filtering; excluded from ML inputs |

### 2.2 The Match-Level Data Leakage Discovery
During Phase 1 auditing, a severe data leakage flaw was discovered in the original pre-packaged Hugging Face dataset partitions:
- **Unique matches in entire dataset:** 3,464.
- **Matches in raw Training split:** 3,464 (100% of all matches).
- **Matches in raw Validation split:** 3,152 (100% of which were already present in Training).
- **Matches in raw Testing split:** 3,146 (100% of which were already present in Training).

Because the raw dataset was partitioned via random row-level shuffling, shots taken by the same teams in the exact same matches appeared simultaneously across train, validation, and test sets. Evaluating a model under these conditions creates optimistic bias, because the model memorizes match-specific team dynamics and defensive setups.

### 2.3 Group-Aware Re-Partitioning (Zero-Leakage Guarantee)
To guarantee real-world generalization, ShotIQ deduplicated the dataset (removing 10 duplicate pairs / 20 rows total) and executed deterministic match-group splitting using `match_id`:

$$\text{Matches} = 3,464 \implies \text{Train (2,425 matches, 70.0\%) } \cup \text{ Val (520 matches, 15.0\%) } \cup \text{ Test (519 matches, 15.0\%) }$$

$$\text{Train } \cap \text{ Val } = \emptyset, \quad \text{Train } \cap \text{ Test } = \emptyset, \quad \text{Val } \cap \text{ Test } = \emptyset$$

- **Training Partition:** 61,711 shots (70.1%), Goal Conversion: **11.15%**
- **Validation Partition:** 13,205 shots (15.0%), Goal Conversion: **11.00%**
- **Held-Out Test Partition:** 13,097 shots (14.9%), Goal Conversion: **11.06%**

### 2.4 Coordinate Geometry & Feature Engineering
StatsBomb coordinates operate on a 120 × 80 yard grid, with the opponent's goal center positioned at $(120, 40)$ and the goalposts located at $(120, 36)$ and $(120, 44)$ (goal width = 8 yards).
1. **Euclidean Distance to Goal Center:**
   $$d = \sqrt{(120 - x)^2 + (40 - y)^2}$$
2. **Angular Deviation from Central Axis:**
   $$\theta = \arctan\left(\frac{|40 - y|}{\max(|120 - x|, 10^{-6})}\right) \times \frac{180}{\pi}$$
   ShotIQ verified that this exact formulation matches the dataset's ground truth with a maximum discrepancy of $< 0.0001^\circ$ across all 88,013 records.

### 2.5 Scikit-Learn Preprocessing Pipeline
All transformations are integrated into an isolated `ColumnTransformer` fitted strictly on the training partition:
- **Numerical Pipeline:** `SimpleImputer(strategy='median')` followed by `StandardScaler()`.
- **Categorical Pipeline:** `SimpleImputer(strategy='constant', fill_value='Unknown')` followed by `OneHotEncoder(handle_unknown='ignore', sparse_output=False)`.
- **Boolean Pipeline:** Integer casting ($0$ or $1$) to eliminate ambiguity.
The transformed design matrix produces **28 standardized feature dimensions**.

---

# CHAPTER 3 — MACHINE LEARNING MODEL DEVELOPMENT & COMPARISON

### 3.1 Candidate Algorithms
Four binary classification architectures were selected to evaluate linear baselines, transparent decision rules, bagging ensembles, and boosting:
1. **Logistic Regression:**
   $$P(Y = 1 \mid \mathbf{x}) = \sigma(\mathbf{w}^T \mathbf{x} + b) = \frac{1}{1 + e^{-(\mathbf{w}^T \mathbf{x} + b)}}$$
   Provides an optimal convex baseline and direct log-odds interpretability.
2. **Decision Tree Classifier:**
   Employs recursive binary partitioning minimizing Gini impurity. Regularized with `max_depth=6` and `min_samples_leaf=50` to maintain human interpretability without overfitting.
3. **Random Forest Classifier:**
   Ensemble of 150 de-correlated bootstrap decision trees (`max_depth=12`, `min_samples_leaf=30`, `n_jobs=-1`). Reduces variance through bagging.
4. **Gradient Boosting Classifier:**
   Sequential boosting algorithm constructing 150 additive decision stumps (`max_depth=4`, `learning_rate=0.05`, `min_samples_leaf=20`). Minimizes binomial deviance (log-loss) iteratively.

### 3.2 Cross-Validation and Hyperparameter Validation
Hyperparameters were validated using 3-fold `GroupKFold` cross-validation on `match_id` across the 61,711 training records. At no point was the held-out test partition accessed during model selection or tuning.

### 3.3 Empirical Benchmark on Unseen Validation Data
Evaluated on the 13,205 validation shots (520 matches unseen during training):

| Model Name | ROC-AUC | PR-AUC | Brier Score (↓) | Log Loss (↓) | Accuracy | Precision | Recall | F1 Score | Train Time |
|---|---|---|---|---|---|---|---|---|---|
| **Gradient Boosting** ⭐ | **0.8068** | **0.4286** | **0.0789** | **0.2753** | **90.15%** | 68.81% | **19.13%** | **0.2994** | 9.53s |
| **Logistic Regression** | 0.8014 | 0.4164 | 0.0801 | 0.2800 | 90.03% | 71.61% | 15.62% | 0.2565 | **0.26s** |
| **Random Forest** | 0.7982 | 0.4145 | 0.0811 | 0.2838 | 89.72% | **73.30%** | 10.39% | 0.1820 | 0.54s |
| **Decision Tree** | 0.7824 | 0.3689 | 0.0814 | 0.2845 | 90.00% | 67.92% | 17.34% | 0.2763 | 0.22s |

### 3.4 Final Held-Out Test Evaluation
The champion **Gradient Boosting Classifier** was evaluated strictly once on the held-out test partition (13,097 shots / 519 matches):
- **Test ROC-AUC:** **0.8060**
- **Test PR-AUC:** **0.4166** (Baseline: 11.06%)
- **Test Brier Score:** **0.0800**
- **Test Log Loss:** **0.2776**
- **Test Classification Accuracy:** **90.00%**
- **Test Confusion Matrix:** True Negatives: 11,515 | False Positives: 134 | False Negatives: 1,176 | True Positives: 272

---

# CHAPTER 4 — MODEL EXPLAINABILITY & FOOTBALL DOMAIN INSIGHTS

### 4.1 Permutation Importance (Validation ROC-AUC Loss)
Permutation feature importance evaluates the drop in validation performance when a feature's values are randomly shuffled, destroying its relationship with the target:

| Feature | Validation ROC-AUC Drop | Football Significance |
|---|---|---|
| `distance_to_goal` | **-0.2787** | Fundamental driver: distance governs ball flight duration and goalkeeper positioning. |
| `shot_body_part_name` | **-0.0306** | Biomechanical control: foot strikes generate greater velocity and curve than headers. |
| `shot_technique_name` | **-0.0149** | Volleys, lobs, and half-volleys introduce execution variance. |
| `shot_type_name` | **-0.0128** | Set pieces and penalties operate under unique spatial constraints. |
| `angle_to_goal` | **-0.0113** | Wide angles compress the effective goal target area. |
| `play_pattern_name` | **-0.0066** | Tactical phase (fast break vs organized low block). |
| `under_pressure` | **-0.0035** | Physical disruption to shooting technique. |

### 4.2 Logistic Regression Coefficients (Log-Odds Impact)
- **$\beta_{\text{distance}} = -1.583$:** For every standard deviation increase in distance, the log-odds of scoring decrease drastically ($e^{-1.583} \approx 0.205$).
- **$\beta_{\text{angle}} = -0.710$:** Wider deviation angles steadily reduce finishing probability.
- **$\beta_{\text{head}} = -0.897$:** Quantifies the "header discount"—headed shots convert at significantly lower rates than foot strikes from the identical location.
- **$\beta_{\text{penalty}} = +2.84$ in tree / high xG:** Penalties represent an uncontested 12-yard opportunity with historical ~75% conversion.

### 4.3 Probability Calibration (Reliability Diagram)
Evaluating probability truthfulness using 10 uniform probability bins demonstrates that ShotIQ's predicted xG closely hugs the ideal $45^\circ$ calibration diagonal across all probability ranges. The Brier score of **0.0800** confirms that when ShotIQ estimates an xG of 0.25, approximately 25 out of 100 historical attempts resulted in a goal.

---

# CHAPTER 5 — APPLICATION ARCHITECTURE, IMPLEMENTATION & CONCLUSIONS

### 5.1 System Architecture
ShotIQ is engineered with clean modularity, separating data acquisition, mathematical feature engineering, pipeline preprocessing, model training, explainability extraction, and presentation:

```text
shot_pred/
├── data/
│   ├── raw/                 # Original HF partitions (preserved)
│   └── processed/           # Zero-leakage group splits (train/val/test)
├── models/
│   ├── best_model.joblib    # Serialized champion pipeline
│   ├── all_models.joblib    # All 4 fitted model pipelines
│   ├── model_metrics.json   # Machine-readable benchmarks
│   └── explainability_data.json
├── outputs/
│   ├── plots/               # 16 publication-quality analytics charts
│   └── reports/             # Technical reports and slide deck
├── src/
│   ├── data_loader.py       # Acquisition, audit & group partitioning
│   ├── feature_engineering.py # Geometry trigonometry
│   ├── preprocessing.py     # ColumnTransformer specifications
│   ├── train.py             # Model training & serialization
│   ├── evaluate.py          # Multi-metric evaluation & curves
│   ├── explainability.py    # Permutation & coefficient analysis
│   └── predict.py           # Real-time inference engine
├── app/
│   ├── Home.py              # Page 1: Overview & Dataset KPIs
│   ├── ui_utils.py          # Shared CSS, sidebar, and cached loaders
│   └── pages/
│       ├── 1_Shot_Analysis.py    # Page 2: Pitch Maps & Heatmaps
│       ├── 2_Model_Evaluation.py # Page 3: Evaluation & Explainability
│       └── 3_Shot_Predictor.py   # Page 4: Interactive Pitch & xG Engine
├── tests/
│   ├── test_phase1.py through test_phase6.py (28 automated unit tests)
├── requirements.txt
├── README.md
└── run.py                   # Application launcher
```

### 5.2 Interactive Dashboard Capabilities
Built with Streamlit, Plotly, and mplsoccer:
1. **Overview:** Dynamic filtering across competitions, seasons, and teams with interactive donut charts and outcome distributions.
2. **Shot Analysis:** Attacking half-pitch shot map, 2D Gaussian density danger zones, and empirical conversion decay curves.
3. **Model Evaluation:** Interactive validation benchmark table, tabbed diagnostic curves (ROC, PR, Calibration, Confusion Matrix), and feature importance breakdowns.
4. **Shot Predictor:** Live pitch coordinate sliders, landmark presets (penalty, 6-yard box, 18-yard box), visual trajectory line and goalmouth angle cone, qualitative difficulty rating, tactical factor interpretation, and multi-model consensus comparison.

### 5.3 Automated Verification Suite
ShotIQ includes a complete test suite comprising **28 automated tests** spanning Phase 1 to Phase 6:
- Zero match leakage verification.
- Pitch coordinate trigonometry validation against landmark coordinates.
- Pipeline transform integrity (NaN resilience, alien category handling).
- Numerical probability bounds ($p \in [0, 1]$ and $\sum p = 1$).
- Physical football sanity tests (penalties > 60%, tap-ins > 25%, 40yd acute angle < 5%).
- Complete Python bytecode compilation of all dashboard pages.

### 5.4 Conclusion & Future Horizons
ShotIQ delivers a production-grade, mathematically sound, and interpretable expected goals machine learning framework. By eliminating match leakage, validating geometric features, optimizing probability calibration, and providing an intuitive interactive pitch interface, the application bridges the gap between complex statistical learning and practical football coaching and tactical analysis.
Future expansions could incorporate 3D shot trajectory z-coordinates (freeze-frame player tracking), goalkeeper positioning data, and contextual game-state variables (minute of match and scoreline margin).
