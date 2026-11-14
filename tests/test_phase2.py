"""
tests/test_phase2.py - Automated Unit & Integration Tests for Phase 2 (Preprocessing & EDA)

To run:
    python tests/test_phase2.py
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_processed_data
from src.feature_engineering import (
    calculate_distance_to_goal,
    calculate_angle_to_goal,
    calculate_subtended_goal_angle,
    validate_dataset_geometry,
    add_engineered_features,
)
from src.preprocessing import (
    build_preprocessor,
    extract_features_and_target,
    get_feature_names,
    FEATURE_COLS,
    TARGET_COL,
)
from src.eda import PLOTS_DIR, REPORTS_DIR


def test_geometry_calculations():
    """Verify geometric formulas at key landmark pitch coordinates."""
    print("[TEST 1/6] Testing geometric coordinate functions...")
    
    # 1. Goal center: (120, 40)
    assert calculate_distance_to_goal(120.0, 40.0) == 0.0, "Goal center distance should be 0.0"
    
    # 2. Penalty spot: (108, 40) -> exactly 12 yards from goal center
    pen_dist = calculate_distance_to_goal(108.0, 40.0)
    assert np.isclose(pen_dist, 12.0), f"Expected penalty spot distance 12.0, got {pen_dist}"
    
    # 3. Penalty spot angle: straight on -> 0.0 degrees deviation
    pen_angle = calculate_angle_to_goal(108.0, 40.0)
    assert np.isclose(pen_angle, 0.0), f"Expected penalty spot angle 0.0, got {pen_angle}"
    
    # 4. Corner spot: (120, 80) -> 40 yards from goal center, 90 degrees deviation
    corner_dist = calculate_distance_to_goal(120.0, 80.0)
    corner_angle = calculate_angle_to_goal(120.0, 80.0)
    assert np.isclose(corner_dist, 40.0), f"Expected corner distance 40.0, got {corner_dist}"
    assert np.isclose(corner_angle, 90.0), f"Expected corner angle 90.0, got {corner_angle}"
    
    # 5. Subtended goal angle at penalty spot (goal width 8 yards, distance 12 yards)
    # tan(theta / 2) = 4 / 12 = 1/3 -> theta = 2 * arctan(1/3) ~ 36.87 degrees
    sub_angle = calculate_subtended_goal_angle(108.0, 40.0)
    assert 36.0 <= sub_angle <= 37.5, f"Subtended angle at penalty spot out of bounds: {sub_angle}"
    print("  --> PASSED: Geometry matches exact pitch landmarks.")


def test_dataset_geometry_consistency():
    """Verify that dataset precomputed distance and angle match recalculations."""
    print("[TEST 2/6] Testing geometry consistency against dataset...")
    train_df, _, _ = load_processed_data()
    check = validate_dataset_geometry(train_df)
    
    assert check["geometry_is_consistent"], "Recalculated geometry differs from dataset!"
    assert check["max_distance_discrepancy"] < 0.001, f"Max distance discrepancy: {check['max_distance_discrepancy']}"
    assert check["max_angle_discrepancy"] < 0.001, f"Max angle discrepancy: {check['max_angle_discrepancy']}"
    print(f"  --> PASSED: 100% geometric consistency across all {len(train_df):,} shots.")


def test_preprocessor_pipeline():
    """Verify that Scikit-learn ColumnTransformer fits without errors and transforms correctly."""
    print("[TEST 3/6] Testing ColumnTransformer fitting and transformations...")
    train_df, val_df, test_df = load_processed_data()
    
    X_train, y_train = extract_features_and_target(train_df)
    X_val, y_val = extract_features_and_target(val_df)
    X_test, y_test = extract_features_and_target(test_df)
    
    preprocessor = build_preprocessor()
    
    # Fit strictly on train
    X_train_trans = preprocessor.fit_transform(X_train)
    X_val_trans = preprocessor.transform(X_val)
    X_test_trans = preprocessor.transform(X_test)
    
    assert X_train_trans.shape[0] == len(train_df)
    assert X_val_trans.shape[0] == len(val_df)
    assert X_test_trans.shape[0] == len(test_df)
    
    # Check no NaNs
    assert not np.isnan(X_train_trans).any(), "NaNs found in transformed X_train!"
    assert not np.isnan(X_val_trans).any(), "NaNs found in transformed X_val!"
    assert not np.isnan(X_test_trans).any(), "NaNs found in transformed X_test!"
    
    feature_names = get_feature_names(preprocessor)
    assert len(feature_names) == X_train_trans.shape[1]
    print(f"  --> PASSED: Pipeline transformed {X_train_trans.shape[1]} features cleanly without NaNs.")


def test_handling_unseen_categories():
    """Verify that OneHotEncoder handles unknown categories gracefully without error."""
    print("[TEST 4/6] Testing handle_unknown='ignore' on unseen categories...")
    train_df, _, _ = load_processed_data()
    X_train, _ = extract_features_and_target(train_df)
    
    preprocessor = build_preprocessor()
    preprocessor.fit(X_train)
    
    # Create synthetic record with completely alien categories
    unseen_df = pd.DataFrame([{
        "distance_to_goal": 15.0,
        "angle_to_goal": 20.0,
        "under_pressure": 0,
        "shot_body_part_name": "Chest/Knee",
        "shot_technique_name": "Rabona",
        "shot_type_name": "Throw In Direct",
        "play_pattern_name": "Super Counter",
    }])
    
    # Must transform cleanly without raising ValueError
    trans_unseen = preprocessor.transform(unseen_df)
    assert trans_unseen.shape == (1, preprocessor.transform(X_train[:1]).shape[1])
    assert not np.isnan(trans_unseen).any()
    print("  --> PASSED: Unknown categories handled safely via zero-encoding.")


def test_target_extraction():
    """Verify target vector extraction and properties."""
    print("[TEST 5/6] Testing target vector extraction...")
    train_df, _, _ = load_processed_data()
    X_train, y_train = extract_features_and_target(train_df)
    
    assert y_train is not None
    assert len(y_train) == len(train_df)
    assert set(y_train.unique()) == {0, 1}
    assert TARGET_COL not in X_train.columns, "Leakage: target is present in feature matrix!"
    assert "shot_outcome_name" not in X_train.columns, "Leakage: shot_outcome_name in feature matrix!"
    assert "xg_statsbomb" not in X_train.columns, "Leakage: xg_statsbomb in feature matrix!"
    print("  --> PASSED: Target vector isolated with zero feature leakage.")


def test_eda_artifacts_exist():
    """Verify that all EDA charts and report files exist and are populated."""
    print("[TEST 6/6] Testing EDA visualization artifacts...")
    expected_plots = [
        PLOTS_DIR / "eda_target_distribution.png",
        PLOTS_DIR / "eda_pitch_shot_map.png",
        PLOTS_DIR / "eda_pitch_density_heatmap.png",
        PLOTS_DIR / "eda_distance_vs_conversion.png",
        PLOTS_DIR / "eda_angle_vs_conversion.png",
        PLOTS_DIR / "eda_body_part_analysis.png",
        PLOTS_DIR / "eda_technique_analysis.png",
    ]
    for p in expected_plots:
        assert p.exists(), f"Missing EDA plot: {p}"
        assert p.stat().st_size > 1000, f"Plot file seems corrupt/empty: {p}"
        
    report = REPORTS_DIR / "eda_summary.md"
    assert report.exists(), f"Missing EDA summary report: {report}"
    assert report.stat().st_size > 500, f"EDA report too short: {report}"
    print(f"  --> PASSED: All {len(expected_plots)} EDA plots and analytical report verified.")


def run_all_tests():
    print("=" * 60)
    print("RUNNING AUTOMATED UNIT TESTS FOR PHASE 2")
    print("=" * 60)
    test_geometry_calculations()
    test_dataset_geometry_consistency()
    test_preprocessor_pipeline()
    test_handling_unseen_categories()
    test_target_extraction()
    test_eda_artifacts_exist()
    print("=" * 60)
    print("ALL PHASE 2 TESTS PASSED SUCCESSFULLY! (6/6 tests passed)")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
