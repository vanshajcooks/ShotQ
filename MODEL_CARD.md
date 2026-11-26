# ShotIQ Model Card

## Overview

ShotIQ predicts the probability that a football shot results in a goal (Expected Goals / xG) using spatial shot geometry and contextual event attributes.

- **Task:** Binary classification (`is_goal` in `{0, 1}`)
- **Selected Model:** Gradient Boosting Classifier (`scikit-learn` pipeline with preprocessing)
- **Dataset:** 88,013 shots across 3,464 matches from StatsBomb Open Data (`ClementeH/statsbomb-open-data-shots`)
- **Partitioning:** Match-grouped 70% Train (61,711) / 15% Validation (13,205) / 15% Test (13,097) with zero match overlap

---

## Input Features

| Feature | Type | Description |
|---|---|---|
| `distance_to_goal` | Numerical | Euclidean distance in yards from `(x, y)` to goal center `(120, 40)` |
| `angle_to_goal` | Numerical | Angular deviation in degrees relative to goalposts `(120, 36)` and `(120, 44)` |
| `under_pressure` | Boolean | Whether the shooter was under defensive pressure (`0` or `1`) |
| `shot_body_part_name` | Categorical | Body part used (`Right Foot`, `Left Foot`, `Head`, `Other`) |
| `shot_technique_name` | Categorical | Shot execution (`Normal`, `Volley`, `Half Volley`, `Lob`, etc.) |
| `shot_type_name` | Categorical | Situation (`Open Play`, `Free Kick`, `Penalty`, `Corner`, `Kick Off`) |
| `play_pattern_name` | Categorical | Attacking phase (`Regular Play`, `From Counter`, `From Corner`, etc.) |

### Excluded Columns (Leakage Prevention)

- `shot_outcome_name`: Direct post-shot outcome.
- `xg_statsbomb`: Third-party expected goals value excluded to keep predictions independent.
- Player and team identifiers: Excluded so predictions generalize to unseen teams and matches.

---

## Performance Summary (Held-Out Test Set: 13,097 Shots)

| Metric | Value |
|---|---|
| ROC-AUC | 0.8060 |
| PR-AUC | 0.4166 |
| Brier Score | 0.0800 |
| Log Loss | 0.2776 |
| Accuracy | 90.00% |

---

## Limitations

- **No Defender or Goalkeeper Tracking:** StatsBomb open shot records do not include freeze-frame defender or goalkeeper positions for every shot, so goalkeeper positioning and shot-blocking density are not modeled directly.
- **Historical Coverage:** Performance reflects the leagues and seasons included in the StatsBomb Open Data release (overall goal rate: 11.12%).
- **Probabilistic Output:** xG estimates expected scoring frequency across similar historical chances rather than deterministic match outcomes.
