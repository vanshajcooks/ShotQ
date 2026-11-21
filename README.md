# ⚽ ShotIQ — Football Shot Goal Probability Prediction (xG)

> **Understand Every Shot. Predict Every Opportunity.**

ShotIQ is an end-to-end machine learning system and interactive sports analytics dashboard that estimates the probability of a football shot resulting in a goal (Expected Goals / xG) based on shot location geometry and situational characteristics.

Built strictly according to professional quantitative sports analytics standards, ShotIQ eliminates match-level data leakage, validates spatial pitch trigonometry, trains four comparative machine learning models, ensures true probability calibration, and provides a polished 4-page Streamlit application.

---

## 🌟 Key Highlights & Engineering Features

- **Zero Match Leakage:** Audited the public StatsBomb open dataset and resolved a 100% match overlap flaw in default partitions by re-partitioning across **3,464 unique matches** (70% Train, 15% Validation, 15% Test).
- **Exact Coordinate Trigonometry:** Validated StatsBomb's $120 \times 80$ pitch geometry, computing Euclidean distance and goalmouth angular deviation with $100\%$ mathematical precision ($< 0.0001^\circ$ discrepancy).
- **Four Comparative ML Classifiers:** Implemented and benchmarked Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting under strict Scikit-learn pipelines.
- **Champion Performance:** Gradient Boosting achieves a held-out **Test ROC-AUC of 0.8060**, a **PR-AUC of 0.4166** (nearly 4x above the 11.06% baseline), and an exceptional **Brier Score of 0.0800**.
- **Model Explainability:** Extracts Logistic Regression log-odds weights, Tree MDI importances, and validation permutation feature importances.
- **Interactive Streamlit Dashboard:** Features real-time pitch coordinate selection, live goal trajectory and angle cone rendering, xG probability gauges, and multi-model consensus prediction.
- **Comprehensive Automated Testing:** 28 automated unit and integration tests covering data integrity, pipeline transformations, edge-case imputation, probability bounds, and football physical sanity checks.

---

## 📊 Benchmark Results

Evaluated across **13,205 validation shots** and **13,097 held-out test shots** (matches completely unseen during training):

### Validation Set Comparison (Zero Match Leakage)
| Model | ROC-AUC | PR-AUC | Brier Score (↓) | Log Loss (↓) | Accuracy | F1 Score | Train Time |
|---|---|---|---|---|---|---|---|
| **Gradient Boosting** ⭐ | **0.8068** | **0.4286** | **0.0789** | **0.2753** | **90.15%** | **0.2994** | 9.53s |
| **Logistic Regression** | 0.8014 | 0.4164 | 0.0801 | 0.2800 | 90.03% | 0.2565 | **0.26s** |
| **Random Forest** | 0.7982 | 0.4145 | 0.0811 | 0.2838 | 89.72% | 0.1820 | 0.54s |
| **Decision Tree** | 0.7824 | 0.3689 | 0.0814 | 0.2845 | 90.00% | 0.2763 | 0.22s |

### Champion Model Final Held-Out Test Evaluation
| Evaluation Metric | Score | Analytical Interpretation |
|---|---|---|
| **Test ROC-AUC** | **0.8060** | Strong discrimination: true goals are ranked ahead of non-goals over 80.6% of the time. |
| **Test PR-AUC** | **0.4166** | Nearly 4x higher than random chance (11.06%). |
| **Test Brier Score** | **0.0800** | Exceptional probability calibration: squared error between predicted xG and reality is only 0.08. |
| **Test Accuracy** | **90.00%** | Baseline accuracy at default 0.50 threshold. |
| **Physical Sanity Checks** | Passed | Penalties: **74.6% xG** (benchmark ~76%), 5yd Tap-ins: **63.7% xG**, 40yd acute shots: **1.9% xG**. |

---

## 📁 Project Structure

```text
shot_pred/
├── data/
│   ├── raw/                       # Original preserved Hugging Face partitions
│   └── processed/                 # Deduplicated, group-aware zero-leakage splits
├── models/
│   ├── best_model.joblib          # Serialized production pipeline (Champion GB)
│   ├── all_models.joblib          # All 4 fitted Scikit-learn pipelines
│   ├── model_metrics.json         # Structured evaluation metrics
│   └── explainability_data.json   # Coefficients & feature importances
├── outputs/
│   ├── plots/                     # 16 publication-quality analytics charts
│   └── reports/
│       ├── ShotIQ_Final_Report.md # Comprehensive 5-Chapter Academic Report
│       ├── ShotIQ_Presentation.md # Project Presentation Deck & Defense Outline
│       ├── dataset_inspection_report.md
│       ├── eda_summary.md
│       ├── model_evaluation_report.md
│       └── model_explainability_report.md
├── src/
│   ├── data_loader.py             # Data acquisition, audit & group partitioning
│   ├── feature_engineering.py     # Pitch trigonometry (distance & angle from coordinates)
│   ├── preprocessing.py           # Scikit-learn ColumnTransformer pipeline
│   ├── train.py                   # Model training, tuning, and evaluation
│   ├── evaluate.py                # Metric calculations, curves, and confusion matrix
│   ├── explainability.py          # Permutation importance and log-odds coefficients
│   └── predict.py                 # Single-shot inference engine
├── app/
│   ├── Home.py                    # Page 1: Dataset Overview & KPI Explorer
│   ├── ui_utils.py                # Dark sports analytics CSS & cached loaders
│   └── pages/
│       ├── 1_Shot_Analysis.py     # Page 2: mplsoccer Pitch Maps & Heatmaps
│       ├── 2_Model_Evaluation.py   # Page 3: Benchmark Curves & Explainability
│       └── 3_Shot_Predictor.py     # Page 4: Interactive Pitch & Live xG Engine
├── notebooks/
│   └── eda.ipynb                  # Interactive Jupyter exploration notebook
├── tests/
│   ├── test_phase1.py             # Data loading and leakage tests (6 tests)
│   ├── test_phase2.py             # Geometry & preprocessing tests (6 tests)
│   ├── test_phase3.py             # Model training & probability bounds (6 tests)
│   ├── test_phase4.py             # Explainability & coefficient tests (5 tests)
│   ├── test_phase5.py             # Dashboard & inference engine tests (5 tests)
│   └── test_phase6.py             # Edge-case & stress tests (5 tests)
├── requirements.txt               # Pinned dependencies
├── README.md                      # Project documentation
└── run.py                         # Convenience application launcher
```

---

## 🚀 Quickstart Guide

### 1. Environment Setup
Clone the repository and navigate into the project directory:

```bash
cd shot_pred
```

Create and activate a virtual environment:
```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install pinned dependencies:
```bash
pip install -r requirements.txt
```

### 2. Launch the Streamlit Dashboard
Launch the application with a single command:

```powershell
python run.py
```
*Or directly via Streamlit:*
```powershell
streamlit run app/Home.py
```

The application will start immediately at `http://localhost:8501`.

---

## 🧪 Running Automated Unit & Integration Tests

ShotIQ includes a complete test suite of **28 automated unit tests** covering all phases:

```powershell
# Run individual phase test suites:
python tests/test_phase1.py   # Data acquisition & match-group isolation (6 tests)
python tests/test_phase2.py   # Coordinate geometry & ColumnTransformer (6 tests)
python tests/test_phase3.py   # Model training & probability calibration (6 tests)
python tests/test_phase4.py   # Explainability & feature importances (5 tests)
python tests/test_phase5.py   # Dashboard pages & inference helper (5 tests)
python tests/test_phase6.py   # Edge-case missing inputs & stress tests (5 tests)

# Run complete regression test suite:
python tests/test_phase1.py; python tests/test_phase2.py; python tests/test_phase3.py; python tests/test_phase4.py; python tests/test_phase5.py; python tests/test_phase6.py
```

---

## 🏟️ Dashboard Pages Overview

1. **Page 1: Overview (`app/Home.py`):**
   - KPI metric cards: Total shots (88,013), Total goals (9,780), Goal conversion (11.12%), Competitions (11), Matches (3,464).
   - Dynamic multi-dimensional filters by Competition, Season, and Team.
   - Interactive Plotly Donut chart and horizontal outcome breakdown.
   - Competition shot volume vs conversion rate dual-axis chart.

2. **Page 2: Shot Analysis (`app/pages/1_Shot_Analysis.py`):**
   - `mplsoccer` attacking half-pitch shot map showing goals (stars) vs non-goals (dots).
   - 2D Gaussian density danger zone heatmap.
   - Empirical distance decay and angular centrality conversion curves.
   - Body part and shot technique conversion comparisons.

3. **Page 3: Model Evaluation (`app/pages/2_Model_Evaluation.py`):**
   - Full model comparison benchmark table across validation metrics.
   - Tabbed diagnostic charts: Overlaid ROC curves, Precision-Recall curves, Calibration reliability diagram, and Test confusion matrix.
   - Interactive explainability tabs: Tree feature importance (MDI), Permutation importance (ROC-AUC drop), and Logistic Regression directional weights ($\beta$).

4. **Page 4: Interactive Shot Predictor (`app/pages/3_Shot_Predictor.py`):**
   - Pitch coordinate sliders and landmark presets (Penalty spot, 6-yard box, 18-yard box, acute angle, long-range).
   - Live attacking half-pitch rendering: draws the ball location, distance trajectory vector to goal center $(120, 40)$, and shooting angle cone lines to both posts $(120, 36)$ and $(120, 44)$.
   - Real-time xG probability gauge, qualitative difficulty tier, and automated tactical factor explanations.
   - Multi-model consensus comparison: compares predictions from all four models side-by-side.

---

## 📜 Dataset Attribution & Licensing

- **Dataset Source:** Curated by ClementeH on Hugging Face (`ClementeH/statsbomb-open-data-shots`).
- **Original Data Provider:** StatsBomb Open Data.
- **License:** Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0).
- **Compliance:** Proper attribution is maintained throughout reports and application sidebars. Excluded proprietary `xg_statsbomb` from model inputs to ensure completely independent predictive modeling.
