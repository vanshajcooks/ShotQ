"""
src/predict.py - Inference Engine for ShotIQ

Provides helper functions to calculate shot geometry, construct input DataFrames,
and execute probability predictions using the saved model pipeline.
"""

from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
from src.feature_engineering import calculate_distance_to_goal, calculate_angle_to_goal
from src.preprocessing import FEATURE_COLS

BEST_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"


def format_shot_input(
    x: float,
    y: float,
    shot_body_part_name: str = "Right Foot",
    shot_technique_name: str = "Normal",
    shot_type_name: str = "Open Play",
    play_pattern_name: str = "Regular Play",
    under_pressure: int = 0
) -> Tuple[pd.DataFrame, float, float]:
    """
    Constructs a single-row feature DataFrame with calculated distance and angle.
    Returns (input_df, distance_to_goal, angle_to_goal).
    """
    distance = float(calculate_distance_to_goal(x, y))
    angle = float(calculate_angle_to_goal(x, y))
    
    data = {
        "distance_to_goal": [distance],
        "angle_to_goal": [angle],
        "under_pressure": [int(under_pressure)],
        "shot_body_part_name": [str(shot_body_part_name)],
        "shot_technique_name": [str(shot_technique_name)],
        "shot_type_name": [str(shot_type_name)],
        "play_pattern_name": [str(play_pattern_name)],
    }
    input_df = pd.DataFrame(data)[FEATURE_COLS]
    return input_df, distance, angle


def predict_shot_probability(model_pipeline, input_df: pd.DataFrame) -> float:
    """
    Executes inference and returns the predicted goal probability (xG) between 0.0 and 1.0.
    """
    probs = model_pipeline.predict_proba(input_df)
    goal_prob = float(probs[0, 1])
    return goal_prob


def interpret_shot_quality(prob: float, distance: float, angle: float, body_part: str, under_pressure: int, shot_type: str) -> Dict[str, str]:
    """
    Generates a structured qualitative evaluation and tactical assessment for the shot.
    """
    pct = prob * 100.0
    
    if pct >= 60.0:
        tier = "Elite Opportunity (Big Chance)"
        color = "#00FF87"
        summary = "Exceptional goalscoring probability. Usually a penalty kick or point-blank central tap-in."
    elif pct >= 30.0:
        tier = "High-Quality Opportunity"
        color = "#10B981"
        summary = "Prime scoring position inside the penalty box with minimal defensive impediment."
    elif pct >= 15.0:
        tier = "Good Scoring Chance"
        color = "#38BDF8"
        summary = "Dangerous shooting opportunity with a clear sight of goal, converting roughly 1 in 5 times."
    elif pct >= 7.0:
        tier = "Standard Chance"
        color = "#F59E0B"
        summary = "Moderate difficulty strike, typical of edge-of-the-box attempts in crowded play."
    else:
        tier = "Low Probability Attempt"
        color = "#EF4444"
        summary = "Difficult, low-percentage shot influenced heavily by distance or an acute angle."
        
    # Tactical factors
    factors = []
    if distance <= 10.0:
        factors.append(f"Close range ({distance:.1f} yards) creates massive positional advantage.")
    elif distance >= 22.0:
        factors.append(f"Substantial distance ({distance:.1f} yards) gives the goalkeeper ample reaction time.")
        
    if angle <= 15.0:
        factors.append("Central angle provides broad target coverage of both corners.")
    elif angle >= 40.0:
        factors.append(f"Acute shooting angle ({angle:.1f}°) significantly narrows visible goal mouth.")
        
    if body_part == "Head":
        factors.append("Heading reduces execution speed and directional precision compared to feet.")
        
    if under_pressure:
        factors.append("Defensive pressure disrupts shooting posture and timing.")
        
    if shot_type == "Penalty":
        factors.append("Standard 12-yard uncontested penalty situation.")
        
    return {
        "tier": tier,
        "color": color,
        "summary": summary,
        "factors": factors
    }
