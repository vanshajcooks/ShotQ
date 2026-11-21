r"""
tests/test_phase5.py - Automated Unit & Integration Tests for Phase 5 (Streamlit Dashboard & Predictor)

To run:
    .\.venv\Scripts\python.exe tests/test_phase5.py
"""

import sys
import py_compile
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_utils import load_dataset, load_models, load_metrics
from src.predict import format_shot_input, predict_shot_probability, interpret_shot_quality
from src.preprocessing import FEATURE_COLS


def test_dashboard_files_exist():
    """Verify all four Streamlit dashboard pages and helper scripts exist."""
    print("[TEST 1/5] Testing dashboard files existence...")
    expected_files = [
        PROJECT_ROOT / "app" / "Home.py",
        PROJECT_ROOT / "app" / "ui_utils.py",
        PROJECT_ROOT / "app" / "pages" / "1_Shot_Analysis.py",
        PROJECT_ROOT / "app" / "pages" / "2_Model_Evaluation.py",
        PROJECT_ROOT / "app" / "pages" / "3_Shot_Predictor.py",
        PROJECT_ROOT / "run.py",
    ]
    for ef in expected_files:
        assert ef.exists(), f"Missing dashboard file: {ef}"
        assert ef.stat().st_size > 500, f"Dashboard file is too small or empty: {ef}"
        
    print(f"  --> PASSED: All {len(expected_files)} dashboard files verified on disk.")


def test_python_syntax_compilation():
    """Verify clean bytecode compilation of all Streamlit pages with zero syntax errors."""
    print("[TEST 2/5] Testing Python compilation of Streamlit pages...")
    pages = [
        PROJECT_ROOT / "app" / "Home.py",
        PROJECT_ROOT / "app" / "ui_utils.py",
        PROJECT_ROOT / "app" / "pages" / "1_Shot_Analysis.py",
        PROJECT_ROOT / "app" / "pages" / "2_Model_Evaluation.py",
        PROJECT_ROOT / "app" / "pages" / "3_Shot_Predictor.py",
        PROJECT_ROOT / "run.py",
        PROJECT_ROOT / "src" / "predict.py",
    ]
    for p in pages:
        py_compile.compile(str(p), doraise=True)
        
    print(f"  --> PASSED: 100% of dashboard pages compiled with 0 syntax errors.")


def test_data_and_model_caching_loaders():
    """Verify UI data loaders load cached datasets and models properly."""
    print("[TEST 3/5] Testing dashboard data and model loaders...")
    df = load_dataset()
    assert len(df) == 88013, f"Expected 88,013 rows, got {len(df)}"
    assert "distance_to_goal" in df.columns
    assert "angle_to_goal" in df.columns
    
    best_model, all_models = load_models()
    assert hasattr(best_model, "predict_proba")
    assert len(all_models) == 4
    
    metrics, explainability = load_metrics()
    assert "validation_metrics" in metrics
    assert "tree_feature_importances" in explainability
    print("  --> PASSED: UI data loaders successfully retrieved datasets, models, and metrics.")


def test_prediction_inference_engine():
    """Verify single-shot inference engine across all 4 models."""
    print("[TEST 4/5] Testing prediction inference engine...")
    best_model, all_models = load_models()
    
    # Test penalty spot
    input_df, dist, angle = format_shot_input(
        x=108.0, y=40.0,
        shot_body_part_name="Right Foot",
        shot_technique_name="Normal",
        shot_type_name="Penalty",
        play_pattern_name="Regular Play",
        under_pressure=0
    )
    
    assert list(input_df.columns) == FEATURE_COLS
    assert np.isclose(dist, 12.0)
    assert np.isclose(angle, 0.0)
    
    pen_xg = predict_shot_probability(best_model, input_df)
    assert 0.60 <= pen_xg <= 0.95, f"Penalty xG unexpected: {pen_xg:.1%}"
    
    # Test all 4 models
    for name, pipe in all_models.items():
        prob = predict_shot_probability(pipe, input_df)
        assert 0.0 <= prob <= 1.0, f"Model {name} produced invalid prob: {prob}"
        
    print(f"  --> PASSED: Prediction engine executed cleanly across all models (Penalty xG: {pen_xg:.1%}).")


def test_shot_quality_interpretation():
    """Verify tactical qualitative interpretation generation."""
    print("[TEST 5/5] Testing qualitative interpretation logic...")
    qual_high = interpret_shot_quality(
        prob=0.74, distance=12.0, angle=0.0, body_part="Right Foot", under_pressure=0, shot_type="Penalty"
    )
    assert "Elite" in qual_high["tier"] or "Big Chance" in qual_high["tier"]
    assert len(qual_high["factors"]) >= 2
    
    qual_low = interpret_shot_quality(
        prob=0.02, distance=35.0, angle=50.0, body_part="Right Foot", under_pressure=1, shot_type="Open Play"
    )
    assert "Low" in qual_low["tier"]
    assert any("pressure" in f.lower() for f in qual_low["factors"])
    assert any("distance" in f.lower() for f in qual_low["factors"])
    print("  --> PASSED: Tactical interpretations match physical circumstances.")


def run_all_tests():
    print("=" * 60)
    print("RUNNING AUTOMATED UNIT TESTS FOR PHASE 5")
    print("=" * 60)
    test_dashboard_files_exist()
    test_python_syntax_compilation()
    test_data_and_model_caching_loaders()
    test_prediction_inference_engine()
    test_shot_quality_interpretation()
    print("=" * 60)
    print("ALL PHASE 5 TESTS PASSED SUCCESSFULLY! (5/5 tests passed)")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
