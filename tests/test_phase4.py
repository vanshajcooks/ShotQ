r"""
tests/test_phase4.py - Automated Unit & Integration Tests for Phase 4 (Model Explainability)

To run:
    .\.venv\Scripts\python.exe tests/test_phase4.py
"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.train import MODELS_DIR, PLOTS_DIR, REPORTS_DIR


def test_explainability_data_file():
    """Verify explainability_data.json exists and contains all required sections."""
    print("[TEST 1/5] Testing explainability data file integrity...")
    data_path = MODELS_DIR / "explainability_data.json"
    assert data_path.exists(), f"Missing: {data_path}"
    assert data_path.stat().st_size > 500, "explainability_data.json is too small or empty"
    
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    assert "logistic_regression_coefficients" in data
    assert "tree_feature_importances" in data
    assert "permutation_importance" in data
    print("  --> PASSED: explainability_data.json loaded and validated.")


def test_logistic_regression_weights():
    """Verify physical consistency of Logistic Regression coefficients."""
    print("[TEST 2/5] Testing physical validity of Logistic Regression weights...")
    with open(MODELS_DIR / "explainability_data.json", "r", encoding="utf-8") as f:
        data = json.load(f)
        
    coef_map = {row["feature"]: row["coefficient"] for row in data["logistic_regression_coefficients"]}
    
    # Distance: increasing distance must decrease goal odds (negative coefficient)
    assert "distance_to_goal" in coef_map
    assert coef_map["distance_to_goal"] < -0.5, f"Expected negative distance coefficient, got {coef_map['distance_to_goal']}"
    
    # Angle: increasing deviation angle must decrease goal odds (negative coefficient)
    assert "angle_to_goal" in coef_map
    assert coef_map["angle_to_goal"] < 0.0, f"Expected negative angle coefficient, got {coef_map['angle_to_goal']}"
    
    # Head: heading conversion is generally lower than foot conversion
    assert "shot_body_part_name_Head" in coef_map
    assert coef_map["shot_body_part_name_Head"] < 0.0, f"Expected negative header coefficient, got {coef_map['shot_body_part_name_Head']}"
    print("  --> PASSED: Coefficients align with football physics (distance < 0, angle < 0, head < 0).")


def test_tree_importances():
    """Verify tree-based feature importances properties."""
    print("[TEST 3/5] Testing Gradient Boosting feature importances...")
    with open(MODELS_DIR / "explainability_data.json", "r", encoding="utf-8") as f:
        data = json.load(f)
        
    tree_list = data["tree_feature_importances"]
    assert len(tree_list) >= 20
    
    top_feature = tree_list[0]
    assert top_feature["feature"] == "distance_to_goal", f"Expected distance to be top feature, got {top_feature['feature']}"
    assert top_feature["importance"] > 0.40, f"Expected distance importance > 40%, got {top_feature['importance']:.1%}"
    
    total_imp = sum(row["importance"] for row in tree_list)
    assert np.isclose(total_imp, 1.0, atol=0.01), f"Importances do not sum to 1.0: {total_imp}"
    print(f"  --> PASSED: Distance dominates tree splits ({top_feature['importance']:.1%}) and importances sum to 1.0.")


def test_permutation_importance():
    """Verify permutation feature importance rankings on unseen validation data."""
    print("[TEST 4/5] Testing permutation feature importances...")
    with open(MODELS_DIR / "explainability_data.json", "r", encoding="utf-8") as f:
        data = json.load(f)
        
    perm_list = data["permutation_importance"]
    top_perm = perm_list[0]
    
    assert top_perm["feature"] == "distance_to_goal", f"Expected distance to have highest permutation importance, got {top_perm['feature']}"
    assert top_perm["importance_mean"] > 0.15, f"Expected distance importance mean > 0.15, got {top_perm['importance_mean']}"
    
    # All features should have non-negative mean importance (or negligible noise)
    for row in perm_list:
        assert row["importance_mean"] >= -0.01, f"Unexpected negative importance: {row}"
    print(f"  --> PASSED: Permutation confirms distance is the most critical feature (drop: {top_perm['importance_mean']:.4f}).")


def test_explainability_artifacts():
    """Verify explainability plots and markdown report exist."""
    print("[TEST 5/5] Testing explainability plot files and report...")
    plots = [
        PLOTS_DIR / "explainability_logistic_regression_coefficients.png",
        PLOTS_DIR / "explainability_tree_feature_importance.png",
        PLOTS_DIR / "explainability_permutation_importance.png",
        PLOTS_DIR / "explainability_calibration_analysis.png",
    ]
    for p in plots:
        assert p.exists(), f"Missing plot: {p}"
        assert p.stat().st_size > 1000, f"Plot is empty: {p}"
        
    report = REPORTS_DIR / "model_explainability_report.md"
    assert report.exists(), f"Missing report: {report}"
    assert report.stat().st_size > 500, f"Report too short: {report}"
    print(f"  --> PASSED: All {len(plots)} explainability plots and report verified.")


def run_all_tests():
    print("=" * 60)
    print("RUNNING AUTOMATED UNIT TESTS FOR PHASE 4")
    print("=" * 60)
    test_explainability_data_file()
    test_logistic_regression_weights()
    test_tree_importances()
    test_permutation_importance()
    test_explainability_artifacts()
    print("=" * 60)
    print("ALL PHASE 4 TESTS PASSED SUCCESSFULLY! (5/5 tests passed)")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
