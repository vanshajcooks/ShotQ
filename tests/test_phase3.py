r"""
tests/test_phase3.py - Automated Unit & Integration Tests for Phase 3 (Model Training & Evaluation)

To run:
    .\.venv\Scripts\python.exe tests/test_phase3.py
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_processed_data
from src.preprocessing import extract_features_and_target, FEATURE_COLS
from src.feature_engineering import calculate_distance_to_goal, calculate_angle_to_goal
from src.train import MODELS_DIR, PLOTS_DIR, REPORTS_DIR


def test_model_files_exist():
    """Verify serialized model pipelines and metrics exist on disk."""
    print("[TEST 1/6] Testing serialized model files existence...")
    best_model_path = MODELS_DIR / "best_model.joblib"
    all_models_path = MODELS_DIR / "all_models.joblib"
    metrics_path = MODELS_DIR / "model_metrics.json"
    
    assert best_model_path.exists(), f"Missing: {best_model_path}"
    assert all_models_path.exists(), f"Missing: {all_models_path}"
    assert metrics_path.exists(), f"Missing: {metrics_path}"
    
    assert best_model_path.stat().st_size > 1000, "best_model.joblib is empty or corrupted"
    assert all_models_path.stat().st_size > 1000, "all_models.joblib is empty or corrupted"
    assert metrics_path.stat().st_size > 100, "model_metrics.json is empty"
    print("  --> PASSED: Model binaries and metrics JSON verified on disk.")


def test_all_models_loading_and_keys():
    """Verify all 4 models load properly and contain expected pipeline steps."""
    print("[TEST 2/6] Testing all 4 model pipelines loading...")
    all_models = joblib.load(MODELS_DIR / "all_models.joblib")
    expected_names = ["Logistic Regression", "Decision Tree", "Random Forest", "Gradient Boosting"]
    
    for name in expected_names:
        assert name in all_models, f"Model {name} missing from all_models.joblib!"
        pipe = all_models[name]
        assert hasattr(pipe, "predict_proba"), f"Pipeline for {name} has no predict_proba method!"
        assert "preprocessor" in pipe.named_steps, f"Pipeline {name} missing 'preprocessor' step!"
        assert "classifier" in pipe.named_steps, f"Pipeline {name} missing 'classifier' step!"
        
    print(f"  --> PASSED: All {len(expected_names)} pipelines loaded and verified.")


def test_probability_bounds_and_predictions():
    """Verify that predictions on test data produce probabilities strictly bounded in [0, 1]."""
    print("[TEST 3/6] Testing predicted probabilities bounds [0, 1] on test partition...")
    best_pipe = joblib.load(MODELS_DIR / "best_model.joblib")
    _, _, test_df = load_processed_data()
    X_test, _ = extract_features_and_target(test_df)
    
    probs = best_pipe.predict_proba(X_test)
    assert probs.shape == (len(test_df), 2), f"Unexpected probabilities shape: {probs.shape}"
    
    # Range check
    assert (probs >= 0.0).all() and (probs <= 1.0).all(), "Probabilities outside [0, 1] range!"
    # Sum to 1 check
    prob_sums = probs.sum(axis=1)
    assert np.allclose(prob_sums, 1.0), "Class probabilities do not sum to 1.0!"
    print(f"  --> PASSED: 100% of {len(test_df):,} test predictions strictly bounded in [0, 1] and sum to 1.")


def test_football_domain_logic():
    """Verify that the model's predictions align with physical football intuition."""
    print("[TEST 4/6] Testing physical football domain logic...")
    best_pipe = joblib.load(MODELS_DIR / "best_model.joblib")
    
    # Scenario A: Penalty shot (12 yards, central, penalty type)
    pen_dist = calculate_distance_to_goal(108.0, 40.0)
    pen_angle = calculate_angle_to_goal(108.0, 40.0)
    penalty_df = pd.DataFrame([{
        "distance_to_goal": pen_dist,
        "angle_to_goal": pen_angle,
        "under_pressure": 0,
        "shot_body_part_name": "Right Foot",
        "shot_technique_name": "Normal",
        "shot_type_name": "Penalty",
        "play_pattern_name": "Regular Play",
    }])
    pen_xg = best_pipe.predict_proba(penalty_df)[0, 1]
    
    # Scenario B: Point-blank tap-in (5 yards out, central, open play)
    tapin_dist = calculate_distance_to_goal(115.0, 40.0)
    tapin_angle = calculate_angle_to_goal(115.0, 40.0)
    tapin_df = pd.DataFrame([{
        "distance_to_goal": tapin_dist,
        "angle_to_goal": tapin_angle,
        "under_pressure": 0,
        "shot_body_part_name": "Right Foot",
        "shot_technique_name": "Normal",
        "shot_type_name": "Open Play",
        "play_pattern_name": "Regular Play",
    }])
    tapin_xg = best_pipe.predict_proba(tapin_df)[0, 1]
    
    # Scenario C: Long-range wild shot from 40 yards at an acute angle
    long_dist = calculate_distance_to_goal(80.0, 75.0)
    long_angle = calculate_angle_to_goal(80.0, 75.0)
    long_df = pd.DataFrame([{
        "distance_to_goal": long_dist,
        "angle_to_goal": long_angle,
        "under_pressure": 1,
        "shot_body_part_name": "Right Foot",
        "shot_technique_name": "Normal",
        "shot_type_name": "Open Play",
        "play_pattern_name": "Regular Play",
    }])
    long_xg = best_pipe.predict_proba(long_df)[0, 1]
    
    print(f"    - Penalty xG:        {pen_xg:.1%}")
    print(f"    - Point-blank 5yd:   {tapin_xg:.1%}")
    print(f"    - 40yd acute angle:  {long_xg:.1%}")
    
    assert pen_xg > 0.60, f"Penalty xG should be > 60%, got {pen_xg:.1%}"
    assert tapin_xg > 0.25, f"Point-blank tap-in should be > 25%, got {tapin_xg:.1%}"
    assert long_xg < 0.05, f"40yd acute angle shot should be < 5%, got {long_xg:.1%}"
    assert tapin_xg > long_xg, "Point-blank tap-in must have higher xG than 40yd shot!"
    print("  --> PASSED: Model respects true football physics and expected goal dynamics.")


def test_metrics_thresholds():
    """Verify performance metrics meet reasonable quality bars."""
    print("[TEST 5/6] Testing performance metrics thresholds...")
    with open(MODELS_DIR / "model_metrics.json", "r", encoding="utf-8") as f:
        data = json.load(f)
        
    best_name = data["best_model_name"]
    val_m = data["validation_metrics"][best_name]
    test_m = data["test_metrics_best_model"]
    
    assert val_m["roc_auc"] >= 0.75, f"Validation ROC-AUC too low: {val_m['roc_auc']}"
    assert test_m["roc_auc"] >= 0.75, f"Test ROC-AUC too low: {test_m['roc_auc']}"
    assert val_m["brier_score"] <= 0.12, f"Validation Brier Score too high: {val_m['brier_score']}"
    assert test_m["brier_score"] <= 0.12, f"Test Brier Score too high: {test_m['brier_score']}"
    print(f"  --> PASSED: Validation ROC-AUC={val_m['roc_auc']:.4f}, Test ROC-AUC={test_m['roc_auc']:.4f}, Brier={test_m['brier_score']:.4f}.")


def test_visual_and_report_artifacts():
    """Verify that all Phase 3 evaluation plots and the evaluation report exist."""
    print("[TEST 6/6] Testing evaluation plots and report existence...")
    expected_plots = [
        PLOTS_DIR / "roc_curves_comparison.png",
        PLOTS_DIR / "pr_curves_comparison.png",
        PLOTS_DIR / "calibration_curves_comparison.png",
        PLOTS_DIR / "model_comparison_metrics.png",
        PLOTS_DIR / "confusion_matrix_best_model.png",
    ]
    for p in expected_plots:
        assert p.exists(), f"Missing plot: {p}"
        assert p.stat().st_size > 1000, f"Plot is empty: {p}"
        
    report = REPORTS_DIR / "model_evaluation_report.md"
    assert report.exists(), f"Missing report: {report}"
    assert report.stat().st_size > 500, f"Report too short: {report}"
    print(f"  --> PASSED: All {len(expected_plots)} evaluation plots and report verified.")


def run_all_tests():
    print("=" * 60)
    print("RUNNING AUTOMATED UNIT TESTS FOR PHASE 3")
    print("=" * 60)
    test_model_files_exist()
    test_all_models_loading_and_keys()
    test_probability_bounds_and_predictions()
    test_football_domain_logic()
    test_metrics_thresholds()
    test_visual_and_report_artifacts()
    print("=" * 60)
    print("ALL PHASE 3 TESTS PASSED SUCCESSFULLY! (6/6 tests passed)")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
