"""
tests/test_phase1.py - Automated Unit & Integrity Tests for Phase 1

To run:
    python tests/test_phase1.py
"""

import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import DATA_RAW_DIR, DATA_PROCESSED_DIR, REPORTS_DIR, load_processed_data


def test_file_existence():
    """Verify raw, processed, and report files exist on disk."""
    print("[TEST 1/6] Testing file existence...")
    
    raw_files = [
        DATA_RAW_DIR / "raw_train.parquet",
        DATA_RAW_DIR / "raw_validation.parquet",
        DATA_RAW_DIR / "raw_test.parquet",
        DATA_RAW_DIR / "raw_train.csv",
        DATA_RAW_DIR / "raw_validation.csv",
        DATA_RAW_DIR / "raw_test.csv",
    ]
    for rf in raw_files:
        assert rf.exists(), f"Missing raw file: {rf}"
        assert rf.stat().st_size > 0, f"Raw file is empty: {rf}"
        
    processed_files = [
        DATA_PROCESSED_DIR / "train.parquet",
        DATA_PROCESSED_DIR / "val.parquet",
        DATA_PROCESSED_DIR / "test.parquet",
        DATA_PROCESSED_DIR / "cleaned_full.parquet",
        DATA_PROCESSED_DIR / "train.csv",
        DATA_PROCESSED_DIR / "val.csv",
        DATA_PROCESSED_DIR / "test.csv",
        DATA_PROCESSED_DIR / "cleaned_full.csv",
    ]
    for pf in processed_files:
        assert pf.exists(), f"Missing processed file: {pf}"
        assert pf.stat().st_size > 0, f"Processed file is empty: {pf}"
        
    report = REPORTS_DIR / "dataset_inspection_report.md"
    assert report.exists(), f"Report file missing: {report}"
    assert report.stat().st_size > 100, f"Report file too small: {report}"
    print("  --> PASSED: All raw, processed, and report files exist.")


def test_processed_data_loading_and_counts():
    """Verify loading logic and record count integrity."""
    print("[TEST 2/6] Testing data loading and row counts...")
    train_df, val_df, test_df = load_processed_data()
    
    total_rows = len(train_df) + len(val_df) + len(test_df)
    assert total_rows == 88013, f"Expected 88,013 deduplicated rows, got {total_rows}"
    assert len(train_df) == 61711, f"Expected 61,711 train rows, got {len(train_df)}"
    assert len(val_df) == 13205, f"Expected 13,205 val rows, got {len(val_df)}"
    assert len(test_df) == 13097, f"Expected 13,097 test rows, got {len(test_df)}"
    
    train_pct = len(train_df) / total_rows
    val_pct = len(val_df) / total_rows
    test_pct = len(test_df) / total_rows
    
    assert 0.69 <= train_pct <= 0.71, f"Train split percentage out of bounds: {train_pct:.2%}"
    assert 0.14 <= val_pct <= 0.16, f"Val split percentage out of bounds: {val_pct:.2%}"
    assert 0.14 <= test_pct <= 0.16, f"Test split percentage out of bounds: {test_pct:.2%}"
    print(f"  --> PASSED: Splits size ({len(train_df):,} / {len(val_df):,} / {len(test_df):,}) match expected 70/15/15 distribution.")


def test_zero_match_leakage():
    """Verify strict group isolation: zero match ID overlap across partitions."""
    print("[TEST 3/6] Testing match-group isolation (zero leakage)...")
    train_df, val_df, test_df = load_processed_data()
    
    train_m = set(train_df["match_id"].unique())
    val_m = set(val_df["match_id"].unique())
    test_m = set(test_df["match_id"].unique())
    
    overlap_tv = train_m.intersection(val_m)
    overlap_tt = train_m.intersection(test_m)
    overlap_vt = val_m.intersection(test_m)
    
    assert len(overlap_tv) == 0, f"LEAKAGE DETECTED: {len(overlap_tv)} matches in both Train and Val!"
    assert len(overlap_tt) == 0, f"LEAKAGE DETECTED: {len(overlap_tt)} matches in both Train and Test!"
    assert len(overlap_vt) == 0, f"LEAKAGE DETECTED: {len(overlap_vt)} matches in both Val and Test!"
    
    total_unique_matches = len(train_m) + len(val_m) + len(test_m)
    assert total_unique_matches == 3464, f"Expected 3,464 unique matches, got {total_unique_matches}"
    print(f"  --> PASSED: Zero match leakage confirmed across all 3,464 matches.")


def test_missing_values_and_duplicates():
    """Verify no missing values and zero duplicate rows in processed data."""
    print("[TEST 4/6] Testing missing values and duplicates...")
    train_df, val_df, test_df = load_processed_data()
    full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    
    null_counts = full_df.isnull().sum()
    assert null_counts.sum() == 0, f"Missing values found:\n{null_counts[null_counts > 0]}"
    
    dup_count = full_df.duplicated().sum()
    assert dup_count == 0, f"Found {dup_count} duplicate rows in processed data!"
    print("  --> PASSED: 0 missing values and 0 duplicate rows.")


def test_schema_and_column_integrity():
    """Verify expected columns and data types."""
    print("[TEST 5/6] Testing schema and columns...")
    train_df, _, _ = load_processed_data()
    
    expected_cols = [
        "match_id", "competition_name", "season_name", "match_date",
        "team", "player", "x", "y", "distance_to_goal", "angle_to_goal",
        "under_pressure", "shot_outcome_name", "shot_body_part_name",
        "shot_technique_name", "shot_type_name", "play_pattern_name",
        "xg_statsbomb", "is_goal"
    ]
    for col in expected_cols:
        assert col in train_df.columns, f"Expected column missing: {col}"
        
    assert train_df["is_goal"].isin([0, 1]).all(), "Target is_goal contains non-binary values!"
    print(f"  --> PASSED: All {len(expected_cols)} columns present with correct target values.")


def test_target_distribution_consistency():
    """Verify goal rate consistency across partitions."""
    print("[TEST 6/6] Testing target distribution consistency...")
    train_df, val_df, test_df = load_processed_data()
    
    train_gr = train_df["is_goal"].mean()
    val_gr = val_df["is_goal"].mean()
    test_gr = test_df["is_goal"].mean()
    
    assert 0.10 <= train_gr <= 0.12, f"Train goal rate unexpected: {train_gr:.4f}"
    assert 0.10 <= val_gr <= 0.12, f"Val goal rate unexpected: {val_gr:.4f}"
    assert 0.10 <= test_gr <= 0.12, f"Test goal rate unexpected: {test_gr:.4f}"
    print(f"  --> PASSED: Goal rates consistent (Train: {train_gr:.2%}, Val: {val_gr:.2%}, Test: {test_gr:.2%}).")


def run_all_tests():
    print("=" * 60)
    print("RUNNING AUTOMATED UNIT TESTS FOR PHASE 1")
    print("=" * 60)
    test_file_existence()
    test_processed_data_loading_and_counts()
    test_zero_match_leakage()
    test_missing_values_and_duplicates()
    test_schema_and_column_integrity()
    test_target_distribution_consistency()
    print("=" * 60)
    print("ALL PHASE 1 TESTS PASSED SUCCESSFULLY! (6/6 tests passed)")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
