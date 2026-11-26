# ShotIQ: Football Shot Goal Probability Prediction (xG)

ShotIQ is a machine learning application and interactive dashboard that estimates Expected Goals (xG), the probability that a football shot results in a goal, from StatsBomb shot coordinates and match context.

It audits and resolves match-level data leakage in the public dataset, benchmarks four scikit-learn classification pipelines, and serves real-time predictions through a four-page Streamlit interface.

---

## Dataset and Zero-Leakage Partitioning

Data is sourced from `ClementeH/statsbomb-open-data-shots` on Hugging Face (derived from StatsBomb Open Data).

Auditing the original Hugging Face splits revealed 100% match overlap across partitions: every match in the raw validation and test splits also appeared in training. To prevent match-level leakage, ShotIQ deduplicates the records (88,013 shots across 3,464 matches) and re-partitions strictly by `match_id`:

| Partition | Matches | Match Share | Shots | Goal Rate | Match Overlap |
|---|---|---|---|---|---|
| Training | 2,425 | 70.0% | 61,711 | 11.15% | 0 |
| Validation | 520 | 15.0% | 13,205 | 11.00% | 0 |
| Test | 519 | 15.0% | 13,097 | 11.06% | 0 |
| Total | 3,464 | 100.0% | 88,013 | 11.12% | 0 |

---

## Model Benchmark

Models are trained on identical features (`distance_to_goal`, `angle_to_goal`, `under_pressure`, `shot_body_part_name`, `shot_technique_name`, `shot_type_name`, `play_pattern_name`) with `xg_statsbomb` and outcome columns excluded. Because goals account for ~11.1% of shots, selection prioritizes ROC-AUC, PR-AUC, and Brier Score over raw accuracy.

### Validation Results (13,205 Shots / 520 Unseen Matches)

| Model | ROC-AUC | PR-AUC | Brier Score | Log Loss | Accuracy | F1 | Train Time |
|---|---|---|---|---|---|---|---|
| Gradient Boosting (Selected) | 0.8068 | 0.4286 | 0.0789 | 0.2753 | 90.15% | 0.2994 | 9.53s |
| Logistic Regression | 0.8014 | 0.4164 | 0.0801 | 0.2800 | 90.03% | 0.2565 | 0.26s |
| Random Forest | 0.7982 | 0.4145 | 0.0811 | 0.2838 | 89.72% | 0.1820 | 0.54s |
| Decision Tree | 0.7824 | 0.3689 | 0.0814 | 0.2845 | 90.00% | 0.2763 | 0.22s |

### Held-Out Test Results: Gradient Boosting (13,097 Shots / 519 Matches)

- **ROC-AUC:** 0.8060
- **PR-AUC:** 0.4166
- **Brier Score:** 0.0800
- **Log Loss:** 0.2776
- **Accuracy:** 90.00%

---

## Setup and Usage

### 1. Clone and Create Virtual Environment

```bash
git clone https://github.com/vanshajcooks/ShotQ.git
cd ShotQ
python -m venv .venv
```

Activate the environment:

```powershell
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Prepare Data and Train Models

```bash
python src/data_loader.py
python src/train.py
python src/explainability.py
```

### 4. Run the Dashboard

```bash
python run.py
```

Open `http://localhost:8501` in your browser.

### 5. Run Tests

```bash
pytest
```

All 33 unit and integration tests cover data loading, coordinate trigonometry, preprocessing, model training, explainability, and edge-case inputs.

---

## Dashboard Pages

- **Home:** Dataset KPIs, competition/season/team filters, outcome breakdown, and competition conversion rates.
- **Shot Analysis:** Attacking half-pitch shot map, KDE density heatmap, distance/angle conversion curves, and body-part/technique breakdowns.
- **Model Evaluation:** Validation benchmark table, ROC/PR/calibration curves, test confusion matrix, permutation importance, and logistic regression weights.
- **Shot Predictor:** Scenario presets, pitch coordinate sliders, live geometry overlay, xG probability readout, and four-model consensus comparison.

---

## Project Structure

```text
ShotQ/
├── .streamlit/
│   └── config.toml                 # Streamlit light editorial theme
├── app/
│   ├── Home.py                     # Navigation shell & Overview page
│   ├── ui_utils.py                 # Styling, sidebar, and cached loaders
│   └── pages/
│       ├── 1_Shot_Analysis.py
│       ├── 2_Model_Evaluation.py
│       └── 3_Shot_Predictor.py
├── models/
│   ├── model_metrics.json          # Saved validation & test metrics
│   └── explainability_data.json    # Feature importances & coefficients
├── notebooks/
│   └── eda.ipynb
├── outputs/
│   ├── plots/                      # Evaluation, EDA, and explainability figures
│   └── reports/                    # Project reports and presentation outline
├── src/
│   ├── data_loader.py              # Download, audit, and match-grouped splits
│   ├── feature_engineering.py      # StatsBomb pitch distance & angle math
│   ├── preprocessing.py            # Scikit-learn ColumnTransformer pipeline
│   ├── train.py                    # Model training, tuning, and serialization
│   ├── evaluate.py                 # Evaluation metrics and diagnostic plots
│   ├── explainability.py           # Permutation importance & coefficients
│   └── predict.py                  # Single-shot inference and interpretation
├── tests/
│   ├── test_phase1.py ... test_phase6.py
├── MODEL_CARD.md                   # Model specification, inputs, and limits
├── requirements.txt
└── run.py
```

---

## Reports and Attribution

- Detailed documentation is available in [outputs/reports/ShotIQ_Final_Report.md](outputs/reports/ShotIQ_Final_Report.md), [outputs/reports/ShotIQ_Presentation.md](outputs/reports/ShotIQ_Presentation.md), and [MODEL_CARD.md](MODEL_CARD.md).
- **Data Source:** StatsBomb Open Data curated on Hugging Face (`ClementeH/statsbomb-open-data-shots`), licensed under **CC BY-SA 4.0**.
