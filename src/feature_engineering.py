

import numpy as np
import pandas as pd
from typing import Tuple, Union


GOAL_CENTER_X = 120.0
GOAL_CENTER_Y = 40.0
POST_TOP_Y = 44.0
POST_BOTTOM_Y = 36.0


def calculate_distance_to_goal(x: Union[float, np.ndarray, pd.Series], 
                                y: Union[float, np.ndarray, pd.Series]) -> Union[float, np.ndarray, pd.Series]:
    
    dx = GOAL_CENTER_X - x
    dy = GOAL_CENTER_Y - y
    return np.sqrt(dx**2 + dy**2)


def calculate_angle_to_goal(x: Union[float, np.ndarray, pd.Series], 
                            y: Union[float, np.ndarray, pd.Series]) -> Union[float, np.ndarray, pd.Series]:
    
    dx = np.maximum(np.abs(GOAL_CENTER_X - x), 1e-6)  # Handles shots on or slightly beyond goal line
    dy = np.abs(GOAL_CENTER_Y - y)
    angle_rad = np.arctan2(dy, dx)
    return np.degrees(angle_rad)


def calculate_subtended_goal_angle(x: Union[float, np.ndarray, pd.Series], 
                                   y: Union[float, np.ndarray, pd.Series]) -> Union[float, np.ndarray, pd.Series]:
    
    v1_x = GOAL_CENTER_X - x
    v1_y = POST_BOTTOM_Y - y
    v2_x = GOAL_CENTER_X - x
    v2_y = POST_TOP_Y - y
    
    dot = v1_x * v2_x + v1_y * v2_y
    norm1 = np.sqrt(v1_x**2 + v1_y**2)
    norm2 = np.sqrt(v2_x**2 + v2_y**2)
    
    denom = np.maximum(norm1 * norm2, 1e-6)
    cos_theta = np.clip(dot / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


def validate_dataset_geometry(df: pd.DataFrame) -> dict:
    
    recalc_dist = calculate_distance_to_goal(df["x"], df["y"])
    recalc_angle = calculate_angle_to_goal(df["x"], df["y"])
    
    dist_diff = np.abs(df["distance_to_goal"] - recalc_dist)
    angle_diff = np.abs(df["angle_to_goal"] - recalc_angle)
    
    return {
        "max_distance_discrepancy": float(dist_diff.max()),
        "mean_distance_discrepancy": float(dist_diff.mean()),
        "max_angle_discrepancy": float(angle_diff.max()),
        "mean_angle_discrepancy": float(angle_diff.mean()),
        "geometry_is_consistent": bool(dist_diff.max() < 0.01 and angle_diff.max() < 0.01)
    }


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    
    df_out = df.copy()
    
    # Recalculate or ensure distance and angle
    if "distance_to_goal" not in df_out.columns:
        df_out["distance_to_goal"] = calculate_distance_to_goal(df_out["x"], df_out["y"])
    if "angle_to_goal" not in df_out.columns:
        df_out["angle_to_goal"] = calculate_angle_to_goal(df_out["x"], df_out["y"])
        
    # Also add subtended angle as an informative geometric descriptor
    df_out["subtended_angle"] = calculate_subtended_goal_angle(df_out["x"], df_out["y"])
    
    # Ensure boolean under_pressure is clean integer
    if "under_pressure" in df_out.columns:
        df_out["under_pressure"] = df_out["under_pressure"].astype(int)
        
    return df_out
