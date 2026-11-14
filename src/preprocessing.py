"""
src/preprocessing.py - Scikit-learn Pipeline Transformers and Dataset Preprocessing

Specifications:
- Numerical features: distance_to_goal, angle_to_goal -> SimpleImputer(median) + StandardScaler
- Categorical features: shot_body_part_name, shot_technique_name, shot_type_name, play_pattern_name
  -> SimpleImputer(fill_value="Unknown") + OneHotEncoder(handle_unknown="ignore", sparse_output=False)
- Boolean features: under_pressure -> converted to 0/1 integer
- Excluded features: shot_outcome_name, xg_statsbomb, player, team, x, y, match_id, match_date, competition_name, season_name
- Target: is_goal
"""

from typing import List, Tuple, Dict
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer


NUMERICAL_FEATURES: List[str] = ["distance_to_goal", "angle_to_goal"]
CATEGORICAL_FEATURES: List[str] = [
    "shot_body_part_name",
    "shot_technique_name",
    "shot_type_name",
    "play_pattern_name",
]
BOOLEAN_FEATURES: List[str] = ["under_pressure"]
FEATURE_COLS: List[str] = NUMERICAL_FEATURES + CATEGORICAL_FEATURES + BOOLEAN_FEATURES
TARGET_COL: str = "is_goal"


def cast_boolean_to_int(df: pd.DataFrame) -> pd.DataFrame:
    """Helper to convert boolean columns or object booleans to numeric integers (0 or 1)."""
    return df.astype(int)


def build_preprocessor() -> ColumnTransformer:
    """
    Constructs the Scikit-learn ColumnTransformer for ShotIQ.
    Applies standard scaling to numericals and one-hot encoding with handle_unknown='ignore'
    to categoricals.
    """
    num_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    
    cat_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    
    bool_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("caster", FunctionTransformer(cast_boolean_to_int, feature_names_out="one-to-one")),
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, NUMERICAL_FEATURES),
            ("cat", cat_pipeline, CATEGORICAL_FEATURES),
            ("bool", bool_pipeline, BOOLEAN_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def extract_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extracts the feature matrix X and target vector y from a dataset DataFrame.
    """
    # Ensure boolean is represented consistently
    df_clean = df.copy()
    if "under_pressure" in df_clean.columns:
        df_clean["under_pressure"] = df_clean["under_pressure"].astype(int)
        
    X = df_clean[FEATURE_COLS].copy()
    y = df_clean[TARGET_COL].astype(int) if TARGET_COL in df_clean.columns else None
    return X, y


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """
    Extracts post-transformation feature names from a fitted ColumnTransformer.
    """
    try:
        return list(preprocessor.get_feature_names_out())
    except Exception:
        # Fallback if get_feature_names_out isn't available
        names = []
        for name, trans, cols in preprocessor.transformers_:
            if name == "remainder" or trans == "drop":
                continue
            if hasattr(trans, "get_feature_names_out"):
                names.extend(trans.get_feature_names_out(cols))
            else:
                names.extend(cols)
        return names
