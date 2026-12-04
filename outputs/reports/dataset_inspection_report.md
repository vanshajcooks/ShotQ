# ShotIQ — Dataset Inspection and Audit Report

## 1. Executive Summary
- **Dataset Source:** Hugging Face `ClementeH/statsbomb-open-data-shots`
- **Total Records (Raw):** 88,023 shots across 18 columns
- **Exact Duplicate Records Found:** 10 (20 rows involved)
- **Total Records (Deduplicated):** 88,013 shots
- **Overall Conversion Rate (`is_goal`):** 11.12% (9,790 goals, 78,233 non-goals)
- **Missing Values:** 0 across all 18 attributes

---

## 2. Match-Level Leakage Audit (Original Hugging Face Partitions)
A critical audit of the default dataset partitions was conducted to verify whether shots from the same match leaked across training, validation, and testing sets.

| Metric | Train Split | Validation Split | Test Split | Total Unique |
|---|---|---|---|---|
| **Rows** | 70,426 | 8,794 | 8,803 | 88,023 |
| **Unique Matches** | 3,464 | 3,152 | 3,146 | 3,464 |

### Raw Partition Overlap Analysis
- **Train vs Validation Overlap:** 3,152 matches (100.0% of Validation matches were already in Train)
- **Train vs Test Overlap:** 3,146 matches (100.0% of Test matches were already in Train)
- **Validation vs Test Overlap:** 2,862 matches

> **Finding:** The default partitions were generated using row-level random sampling. As a result, every match in the validation and test sets appeared in the training set, causing severe data leakage and invalidating real-world generalization.

---

## 3. Group-Aware Re-Partitioning (Zero Leakage)
To guarantee rigorous model evaluation, all records were deduplicated and re-partitioned strictly by `match_id` using a deterministic random seed (`seed=42`).

| Split | Match Count | Match % | Shot Count (Rows) | Row % | Goal Conversion Rate |
|---|---|---|---|---|---|
| **Train** | 2,425 | 70.0% | 61,711 | 70.1% | 11.15% |
| **Validation** | 520 | 15.0% | 13,205 | 15.0% | 11.00% |
| **Test** | 519 | 15.0% | 13,097 | 14.9% | 11.06% |
| **Total** | **3,464** | **100.0%** | **88,013** | **100.0%** | **11.12%** |

### Verified Overlap in Processed Splits
- **Train ∩ Validation:** 0 matches (0.00%)
- **Train ∩ Test:** 0 matches (0.00%)
- **Validation ∩ Test:** 0 matches (0.00%)

---

## 4. Column Schema & Data Types
| Column Name | Data Type | Missing Count | Role in ShotIQ |
|---|---|---|---|
| `match_id` | Integer | 0 | Grouping key for non-leaking splits |
| `competition_name` | String / Object | 0 | Metadata / Dashboard filter |
| `season_name` | String / Object | 0 | Metadata / Dashboard filter |
| `match_date` | String / Object | 0 | Metadata |
| `team` | String / Object | 0 | Metadata / Dashboard filter |
| `player` | String / Object | 0 | Metadata / Dashboard filter |
| `x` | Float | 0 | Spatial coordinate (retained for pitch UI) |
| `y` | Float | 0 | Spatial coordinate (retained for pitch UI) |
| `distance_to_goal` | Float | 0 | Core numerical input feature |
| `angle_to_goal` | Float | 0 | Core numerical input feature |
| `under_pressure` | Boolean | 0 | Core binary input feature |
| `shot_outcome_name` | String / Object | 0 | **Excluded** (Outcome leakage) |
| `shot_body_part_name` | String / Object | 0 | Core categorical input feature |
| `shot_technique_name` | String / Object | 0 | Core categorical input feature |
| `shot_type_name` | String / Object | 0 | Core categorical input feature |
| `play_pattern_name` | String / Object | 0 | Core categorical input feature |
| `xg_statsbomb` | Float | 0 | **Excluded from inputs** (Benchmark reference) |
| `is_goal` | Integer (0/1) | 0 | **Target variable** |

---

## 5. Artifacts Created
- `data/raw/raw_train.parquet` & `raw_train.csv`
- `data/raw/raw_validation.parquet` & `raw_validation.csv`
- `data/raw/raw_test.parquet` & `raw_test.csv`
- `data/processed/train.parquet` & `train.csv`
- `data/processed/val.parquet` & `val.csv`
- `data/processed/test.parquet` & `test.csv`
- `data/processed/cleaned_full.parquet` & `cleaned_full.csv`
