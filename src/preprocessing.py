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
    return df.astype(int)

def build_preprocessor() -> ColumnTransformer:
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
    df_clean = df.copy()
    if "under_pressure" in df_clean.columns:
        df_clean["under_pressure"] = df_clean["under_pressure"].astype(int)
        
    X = df_clean[FEATURE_COLS].copy()
    y = df_clean[TARGET_COL].astype(int) if TARGET_COL in df_clean.columns else None
    return X, y


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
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
