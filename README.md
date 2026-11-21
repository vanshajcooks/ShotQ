# ⚽ ShotIQ — Football Shot Goal Probability Prediction (xG)

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.67.0-FF4B4B.svg?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.9.1-F7931E.svg?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: CC BY-SA 4.0](https://img.shields.io/badge/License-CC%20BY--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-sa/4.0/)
[![Tests: 33/33 Passing](https://img.shields.io/badge/Tests-33%2F33%20Passing-brightgreen.svg)]()
[![Zero Data Leakage](https://img.shields.io/badge/Data%20Splitting-Zero%20Match%20Leakage-00FF87.svg)]()

> **Understand Every Shot. Predict Every Opportunity.**

ShotIQ is an end-to-end machine learning application and interactive football analytics dashboard designed to estimate the probability of a football shot resulting in a goal (**Expected Goals / xG**), based on spatial pitch coordinates, biomechanical execution, and defensive context.

Built from the ground up according to professional sports analytics methodology, ShotIQ resolves a **critical 100% match overlap flaw** in public dataset partitions, validates spatial pitch trigonometry, benchmarks four machine learning architectures, enforces true probability calibration, and provides an intuitive 4-page Streamlit dashboard for analysts, coaches, and enthusiasts.

---

## 📑 Table of Contents
- [Key Features](#-key-features)
- [The Critical Discovery: Zero-Leakage Data Splitting](#-the-critical-discovery-zero-leakage-data-splitting)
- [Model Performance & Evaluation Benchmark](#-model-performance--evaluation-benchmark)
- [Quickstart Guide (2-Minute Setup)](#-quickstart-guide-2-minute-setup)
- [Interactive Dashboard Walkthrough](#-interactive-dashboard-walkthrough)
- [Programmatic API Usage](#-programmatic-api-usage)
- [Running Automated Unit Tests](#-running-automated-unit-tests)
- [Repository Directory Structure](#-repository-directory-structure)
- [Dataset Attribution & Licensing](#-dataset-attribution--licensing)

---

## 🌟 Key Features

- **Zero Match-Level Data Leakage:** Re-partitioned the 88,013 StatsBomb open dataset strictly by `match_id` across 3,464 unique matches (70% Train, 15% Validation, 15% Test) ensuring no match appears in more than one partition.
- **Exact Coordinate Trigonometry:** Validated pitch geometry on StatsBomb's $120 \times 80$ grid, calculating Euclidean distance and goalmouth deviation angle with $< 0.0001^\circ$ discrepancy against ground truth.
- **Four Benchmarked ML Classifiers:** Compared Logistic Regression (linear baseline), Decision Tree (interpretable), Random Forest (bagging ensemble), and Gradient Boosting (boosting champion) under strict cross-validation.
- **Production-Grade Calibration:** Champion Gradient Boosting achieves a held-out **Test ROC-AUC of 0.8060**, a **PR-AUC of 0.4166** (nearly 4x above the 11.06% baseline), and an exceptional **Brier Score of 0.0800**.
- **Model Explainability:** Extracts Logistic Regression log-odds weights ($\beta$), Tree MDI feature importances, and validation permutation importances (ROC-AUC drop).
- **Interactive Streamlit Platform:** Dark sports analytics interface featuring live pitch coordinate selection, visual goal trajectory and angle cone lines, qualitative difficulty ratings, and multi-model consensus prediction.
- **28 Automated Unit Tests:** 100% passing test suite verifying coordinate trigonometry, pipeline transformation integrity, extreme boundary coordinates, and football physical sanity checks.

---

## 🔍 The Critical Discovery: Zero-Leakage Data Splitting

During Phase 1 data auditing, we discovered a severe flaw in the default Hugging Face partitions (`ClementeH/statsbomb-open-data-shots`):
- **Total Unique Matches:** 3,464.
- **Matches in raw Training split:** 3,464 (100% of the dataset).
- **Matches in raw Validation split:** 3,152 (100% of which were already present in Training).
- **Matches in raw Testing split:** 3,146 (100% of which were already present in Training).

Because default partitions were generated via random row-level shuffling, shots taken in the exact same match appeared simultaneously across train, validation, and test sets. This creates severe data leakage—the model memorizes team lineups, match tactics, and opposition defensive quality.

### The ShotIQ Solution: Group-Aware Partitioning
ShotIQ deduplicated records (removing 10 duplicate pairs / 20 rows total) and re-partitioned strictly by `match_id` using a deterministic seed:

| Partition | Unique Matches | Match % | Total Shots | Row % | Goal Conversion Rate | Match Overlap |
|---|---|---|---|---|---|---|
| **Training** | 2,425 | 70.0% | 61,711 | 70.1% | 11.15% | **0 matches** |
| **Validation** | 520 | 15.0% | 13,205 | 15.0% | 11.00% | **0 matches** |
| **Held-Out Test** | 519 | 14.9% | 13,097 | 14.9% | 11.06% | **0 matches** |
| **Total Cleaned** | **3,464** | **100.0%** | **88,013** | **100.0%** | **11.12%** | **0% Leakage** |

---

## 📊 Model Performance & Evaluation Benchmark

Because goals represent only ~11.1% of shots, models were evaluated on **ROC-AUC, PR-AUC (Average Precision), Brier Score (calibration error), Log Loss, and F1-score**, rather than raw accuracy alone.

### Validation Set Comparison (13,205 Unseen Shots / 520 Matches)
| Model Architecture | ROC-AUC | PR-AUC | Brier Score (↓) | Log Loss (↓) | Accuracy | F1 Score | Train Time |
|---|---|---|---|---|---|---|---|
| **Gradient Boosting** ⭐ *(Champion)* | **0.8068** | **0.4286** | **0.0789** | **0.2753** | **90.15%** | **0.2994** | 9.53s |
| **Logistic Regression** *(Baseline)* | 0.8014 | 0.4164 | 0.0801 | 0.2800 | 90.03% | 0.2565 | **0.26s** |
| **Random Forest** *(Ensemble)* | 0.7982 | 0.4145 | 0.0811 | 0.2838 | 89.72% | 0.1820 | 0.54s |
| **Decision Tree** *(Interpretable)* | 0.7824 | 0.3689 | 0.0814 | 0.2845 | 90.00% | 0.2763 | 0.22s |

### Champion Model Final Held-Out Test Evaluation (13,097 Shots / 519 Matches)
| Metric | Test Score | Football Domain Interpretation |
|---|---|---|
| **ROC-AUC** | **0.8060** | Strong discrimination: true goals are ranked ahead of non-goals over 80.6% of the time. |
| **PR-AUC** | **0.4166** | Nearly **4x higher** than the 11.06% random chance baseline. |
| **Brier Score** | **0.0800** | Exceptional probability calibration: mean squared probability error is only 0.08. |
| **Log Loss** | **0.2776** | Low entropy loss across predicted probability distributions. |
| **Test Accuracy** | **90.00%** | Baseline accuracy at default 0.50 threshold. |
| **Physical Sanity Checks** | **Passed** | Penalty kick: **74.6% xG** (benchmark ~76%), 5yd tap-in: **63.7% xG**, 40yd acute shot: **1.9% xG**. |

---

## 🚀 Quickstart Guide (2-Minute Setup)

Follow these steps to set up and run the entire project from scratch on any machine:

### 1. Clone the Repository
```bash
git clone https://github.com/<YOUR-USERNAME>/ShotIQ.git
cd ShotIQ
```

### 2. Create and Activate a Virtual Environment
```bash
# On Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# On Windows (Command Prompt)
python -m venv .venv
.\.venv\Scripts\activate.bat

# On macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download & Partition Dataset (Zero Leakage)
Downloads the open StatsBomb dataset from Hugging Face and creates deterministic, group-aware train/val/test splits (takes ~5 seconds):
```bash
python src/data_loader.py
```

### 5. Train & Evaluate Models
Trains all four models, validates parameters, evaluates on validation/test sets, and serializes the production pipeline (takes ~10 seconds):
```bash
python src/train.py
```

### 6. Extract Model Explainability
Extracts permutation importances, tree importances, and logistic regression weights:
```bash
python src/explainability.py
```

### 7. Launch the Streamlit Dashboard
```bash
python run.py
# Or directly via Streamlit:
streamlit run app/Home.py
```
Open **`http://localhost:8501`** in your browser.

---

## 🏟️ Interactive Dashboard Walkthrough

The application features a dark sports analytics UI (`#0E1117`, card background `#161B22`, pitch green `#00FF87`):

### Page 1: Overview (`app/Home.py`)
- **KPI Cards:** Real-time metrics for Total Shots (88,013), Goals (9,780), Conversion Rate (11.12%), Competitions (11), Matches (3,464).
- **Interactive Filters:** Filter by Competition, Season, and Team.
- **Visualizations:** Donut chart of goal proportions, horizontal bar chart of shot outcomes, and competition volume vs conversion dual-axis chart.

### Page 2: Shot Analysis (`app/pages/1_Shot_Analysis.py`)
- **Attacking Half-Pitch Map:** Uses `mplsoccer.VerticalPitch` displaying Goals (stars) vs Non-Goals (dots) with sample limit controls.
- **Spatial Heatmap:** 2D kernel density surface highlighting prime attacking danger zones in the penalty box.
- **Empirical Decay Curves:** Plotly dual-axis curves showing distance decay and angular centrality.
- **Biomechanical Breakdowns:** Comparative charts for shooting body parts and techniques.

### Page 3: Model Evaluation (`app/pages/2_Model_Evaluation.py`)
- **Benchmark Table:** Comparative validation metrics across all 4 models.
- **Diagnostic Curves:** Overlaid ROC curves, Precision-Recall curves, Calibration reliability diagram, and held-out Test confusion matrix.
- **Explainability Tabs:** Tree feature importance (% MDI), Permutation importance (ROC-AUC drop), and Logistic Regression directional weights ($\beta$).

### Page 4: Interactive Shot Predictor (`app/pages/3_Shot_Predictor.py`)
- **Pitch Landmark Presets:** One-click presets for Penalty Spot (12yd), 6-Yard Tap-in, Edge of Box (18yd), Wide Acute Angle, and Long-Range Speculation.
- **Coordinate Sliders:** Interactive sliders for Length ($X \in [60, 120]$) and Width ($Y \in [0, 80]$).
- **Live Pitch Rendering:** Draws the ball location, distance trajectory vector to goal center $(120, 40)$, and shooting angle cone lines to both posts $(120, 36)$ and $(120, 44)$.
- **Real-Time Prediction Gauge:** Displays predicted xG percentage, qualitative difficulty tier, and automated tactical factor explanations.
- **Multi-Model Consensus:** Compares predictions from all four models side-by-side.

---

## 💻 Programmatic API Usage

You can also use ShotIQ as a Python library to compute xG in your own scripts or notebooks:

```python
import joblib
from src.predict import format_shot_input, predict_shot_probability, interpret_shot_quality

# 1. Load the serialized champion pipeline
model = joblib.load("models/best_model.joblib")

# 2. Format a hypothetical shot (e.g. 10 yards out, central, right foot, pressured)
input_df, distance, angle = format_shot_input(
    x=110.0,
    y=40.0,
    shot_body_part_name="Right Foot",
    shot_technique_name="Normal",
    shot_type_name="Open Play",
    play_pattern_name="Regular Play",
    under_pressure=1
)

# 3. Compute Goal Probability (xG)
xg = predict_shot_probability(model, input_df)
print(f"Distance: {distance:.1f} yd | Angle: {angle:.1f}°")
print(f"Predicted xG: {xg:.1%}")

# 4. Generate Tactical Interpretation
insights = interpret_shot_quality(xg, distance, angle, "Right Foot", 1, "Open Play")
print(f"Quality Tier: {insights['tier']}")
for factor in insights['factors']:
    print(f" - {factor}")
```

---

## 🧪 Running Automated Unit Tests

ShotIQ includes a complete test suite of **33 automated unit and integration tests** covering all 6 phases:

```powershell
# Run the entire test suite using pytest:
pytest

# Or run individual phase test scripts:
python tests/test_phase1.py   # Data loading and zero match leakage (6 tests)
python tests/test_phase2.py   # Coordinate trigonometry & ColumnTransformer (6 tests)
python tests/test_phase3.py   # Model training & probability bounds [0, 1] (6 tests)
python tests/test_phase4.py   # Explainability & feature importances (5 tests)
python tests/test_phase5.py   # Dashboard pages compilation & inference (5 tests)
python tests/test_phase6.py   # Edge-case missing inputs & stress tests (5 tests)
```

*Expected output: All 33 unit tests pass 100% with zero errors and zero warnings.*

---

## 📁 Repository Directory Structure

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
│   ├── __init__.py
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

## 📜 Dataset Attribution & Licensing

- **Dataset Source:** Curated by ClementeH on Hugging Face (`ClementeH/statsbomb-open-data-shots`).
- **Original Data Provider:** StatsBomb Open Data.
- **License:** Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0).
- **Compliance:** Proper attribution is maintained throughout reports and application sidebars. Excluded proprietary `xg_statsbomb` from model inputs to ensure completely independent predictive modeling.
- **Academic Citation:** If using ShotIQ in academic research, please cite the StatsBomb Open Data repository and this repository.
