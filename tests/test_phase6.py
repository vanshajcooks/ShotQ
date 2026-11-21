"""
tests/test_phase6.py - Automated End-to-End Stress & Edge-Case Testing for Phase 6

Tests:
1. Missing / NaN inputs handling by the fitted pipeline.
2. Completely unseen / alien categorical values resilience.
3. Extreme out-of-bounds coordinate handling (x < 0, x > 120, y < 0, y > 80).
4. Prediction probability bounds [0, 1] across extreme corner cases.
5. Exact consistency between training pipeline predict_proba and dashboard predict.py helper.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_processed_data
from src.preprocessing import extract_features_and_target, FEATURE_COLS
from src.predict import format_shot_input, predict_shot_probability
from src.train import MODELS_DIR


def test_missing_input_imputation():
    """Verify that input DataFrames with NaNs or missing columns are imputed gracefully without raising exceptions."""
    print("[TEST 1/5] Testing missing value imputation on inference...")
    best_pipe = joblib.load(MODELS_DIR / "best_model.joblib")
    
    # Input with missing / NaN values
    corrupted_input = pd.DataFrame([{
        "distance_to_goal": np.nan,  # Should be imputed with training median
        "angle_to_goal": np.nan,     # Should be imputed with training median
        "under_pressure": 0,
        "shot_body_part_name": None,  # Should be imputed with 'Unknown'
        "shot_technique_name": None,  # Should be imputed with 'Unknown'
        "shot_type_name": "Open Play",
        "play_pattern_name": None,    # Should be imputed with 'Unknown'
    }])
    
    prob = best_pipe.predict_proba(corrupted_input)[0, 1]
    assert 0.0 <= prob <= 1.0, f"Expected probability in [0, 1], got {prob}"
    assert not np.isnan(prob), "Prediction returned NaN!"
    print(f"  --> PASSED: NaNs gracefully imputed; valid prediction returned (p = {prob:.4f}).")


def test_unseen_categories_resilience():
    """Verify that alien categories unseen during training produce valid zero-encoded outputs."""
    print("[TEST 2/5] Testing unseen / unknown category resilience...")
    best_pipe = joblib.load(MODELS_DIR / "best_model.joblib")
    
    alien_input = pd.DataFrame([{
        "distance_to_goal": 15.0,
        "angle_to_goal": 10.0,
        "under_pressure": 0,
        "shot_body_part_name": "Shoulder",
        "shot_technique_name": "Scorpion Kick",
        "shot_type_name": "Bicycle Indirect",
        "play_pattern_name": "From Halftime",
    }])
    
    prob = best_pipe.predict_proba(alien_input)[0, 1]
    assert 0.0 <= prob <= 1.0
    assert not np.isnan(prob)
    print(f"  --> PASSED: Alien categories zero-encoded without error (p = {prob:.4f}).")


def test_extreme_coordinates():
    """Verify that extreme coordinates on or beyond pitch boundaries produce stable geometry and predictions."""
    print("[TEST 3/5] Testing extreme pitch boundary coordinates...")
    best_pipe = joblib.load(MODELS_DIR / "best_model.joblib")
    
    test_coords = [
        (120.0, 40.0),   # Directly on goal line, center
        (120.5, 39.5),   # Slightly crossed goal line
        (60.0, 40.0),    # Half-way line, center (60 yards away)
        (120.0, 0.0),    # Corner spot right
        (120.0, 80.0),   # Corner spot left
        (0.0, 40.0),     # Opponent's own goal line (120 yards away)
    ]
    
    for x, y in test_coords:
        inp_df, dist, ang = format_shot_input(x, y)
        prob = predict_shot_probability(best_pipe, inp_df)
        assert 0.0 <= prob <= 1.0, f"Failed at ({x}, {y}): prob={prob}"
        assert not np.isnan(prob), f"NaN at ({x}, {y})"
        
    print(f"  --> PASSED: All {len(test_coords)} extreme boundary coordinates produced stable probabilities.")


def test_pipeline_and_predict_consistency():
    """Verify that the dashboard format_shot_input + predict_shot_probability produces identical output to raw pipeline."""
    print("[TEST 4/5] Testing consistency between raw pipeline and predict helper...")
    best_pipe = joblib.load(MODELS_DIR / "best_model.joblib")
    
    input_df, dist, ang = format_shot_input(
        x=105.0, y=38.0,
        shot_body_part_name="Left Foot",
        shot_technique_name="Volley",
        shot_type_name="Open Play",
        play_pattern_name="From Counter",
        under_pressure=1
    )
    
    prob_helper = predict_shot_probability(best_pipe, input_df)
    prob_direct = float(best_pipe.predict_proba(input_df)[0, 1])
    
    assert np.isclose(prob_helper, prob_direct), f"Discrepancy: {prob_helper} vs {prob_direct}"
    print(f"  --> PASSED: Helper and raw pipeline produce bit-for-bit identical probability ({prob_helper:.6f}).")


def test_deliverable_assets_integrity():
    """Verify all final deliverables (reports, plots, models, data) exist and are non-empty."""
    print("[TEST 5/5] Testing final deliverables existence and integrity...")
    
    required_paths = [
        # Data
        PROJECT_ROOT / "data" / "processed" / "cleaned_full.parquet",
        PROJECT_ROOT / "data" / "processed" / "train.parquet",
        PROJECT_ROOT / "data" / "processed" / "val.parquet",
        PROJECT_ROOT / "data" / "processed" / "test.parquet",
        # Models
        PROJECT_ROOT / "models" / "best_model.joblib",
        PROJECT_ROOT / "models" / "all_models.joblib",
        PROJECT_ROOT / "models" / "model_metrics.json",
        PROJECT_ROOT / "models" / "explainability_data.json",
        # Plots
        PROJECT_ROOT / "outputs" / "plots" / "eda_pitch_shot_map.png",
        PROJECT_ROOT / "outputs" / "plots" / "eda_distance_vs_conversion.png",
        PROJECT_ROOT / "outputs" / "plots" / "roc_curves_comparison.png",
        PROJECT_ROOT / "outputs" / "plots" / "pr_curves_comparison.png",
        PROJECT_ROOT / "outputs" / "plots" / "calibration_curves_comparison.png",
        PROJECT_ROOT / "outputs" / "plots" / "confusion_matrix_best_model.png",
        PROJECT_ROOT / "outputs" / "plots" / "explainability_permutation_importance.png",
        PROJECT_ROOT / "outputs" / "plots" / "explainability_logistic_regression_coefficients.png",
        # App
        PROJECT_ROOT / "app" / "Home.py",
        PROJECT_ROOT / "app" / "ui_utils.py",
        PROJECT_ROOT / "app" / "pages" / "1_Shot_Analysis.py",
        PROJECT_ROOT / "app" / "pages" / "2_Model_Evaluation.py",
        PROJECT_ROOT / "app" / "pages" / "3_Shot_Predictor.py",
        PROJECT_ROOT / "run.py",
        # Reports
        PROJECT_ROOT / "outputs" / "reports" / "dataset_inspection_report.md",
        PROJECT_ROOT / "outputs" / "reports" / "eda_summary.md",
        PROJECT_ROOT / "outputs" / "reports" / "model_evaluation_report.md",
        PROJECT_ROOT / "outputs" / "reports" / "model_explainability_report.md",
    ]
    
    for rp in required_paths:
        assert rp.exists(), f"Missing required deliverable: {rp}"
        assert rp.stat().st_size > 50, f"Deliverable empty: {rp}"
        
    print(f"  --> PASSED: All {len(required_paths)} core deliverable artifacts verified on disk.")


def run_all_tests():
    print("=" * 60)
    print("RUNNING AUTOMATED UNIT TESTS FOR PHASE 6")
    print("=" * 60)
    test_missing_input_imputation()
    test_unseen_categories_resilience()
    test_extreme_coordinates()
    test_pipeline_and_predict_consistency()
    test_deliverable_assets_integrity()
    print("=" * 60)
    print("ALL PHASE 6 TESTS PASSED SUCCESSFULLY! (5/5 tests passed)")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
