"""
app/ui_utils.py - ShotIQ Shared UI Components, Styling, and Data Loaders
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np
import joblib
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engineering import calculate_distance_to_goal, calculate_angle_to_goal

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_full.parquet"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"


def apply_custom_css():
    """Injects high-end dark sports analytics CSS styling."""
    st.markdown("""
        <style>
        /* Base page styling */
        .stApp {
            background-color: #0E1117;
            color: #FFFFFF;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        }
        
        /* Metric Card Container */
        .kpi-container {
            background: linear-gradient(135deg, #161B22 0%, #1F2937 100%);
            border: 1px solid #30363D;
            border-radius: 10px;
            padding: 16px 20px;
            margin-bottom: 15px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.3);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }
        .kpi-container:hover {
            border-color: #00FF87;
            transform: translateY(-2px);
        }
        .kpi-title {
            color: #9CA3AF;
            font-size: 0.85rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 6px;
        }
        .kpi-value {
            color: #FFFFFF;
            font-size: 1.9rem;
            font-weight: 800;
            line-height: 1.1;
        }
        .kpi-subtitle {
            color: #00FF87;
            font-size: 0.8rem;
            font-weight: 500;
            margin-top: 4px;
        }
        
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background-color: #111827;
            border-right: 1px solid #1F2937;
        }
        
        /* Custom card */
        .analytics-card {
            background-color: #161B22;
            border: 1px solid #30363D;
            border-radius: 10px;
            padding: 20px;
            margin-bottom: 20px;
        }
        
        /* Highlight text */
        .highlight-green {
            color: #00FF87;
            font-weight: 700;
        }
        .highlight-blue {
            color: #38BDF8;
            font-weight: 700;
        }
        
        /* Badges */
        .badge {
            display: inline-block;
            padding: 3px 9px;
            font-size: 0.75rem;
            font-weight: 700;
            border-radius: 9999px;
            text-transform: uppercase;
        }
        .badge-green {
            background-color: rgba(0, 255, 135, 0.15);
            color: #00FF87;
            border: 1px solid rgba(0, 255, 135, 0.3);
        }
        .badge-blue {
            background-color: rgba(56, 189, 248, 0.15);
            color: #38BDF8;
            border: 1px solid rgba(56, 189, 248, 0.3);
        }
        </style>
    """, unsafe_allow_html=True)


def render_sidebar():
    """Renders the persistent ShotIQ branding and metadata in the Streamlit sidebar."""
    with st.sidebar:
        st.markdown("""
        <div style="text-align: center; padding: 10px 0 20px 0;">
            <div style="font-size: 2.2rem; font-weight: 900; letter-spacing: -1px; color: #FFFFFF;">
                ⚽ SHOT<span style="color: #00FF87;">IQ</span>
            </div>
            <div style="color: #9CA3AF; font-size: 0.82rem; font-weight: 500;">
                Understand Every Shot.<br>Predict Every Opportunity.
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.markdown("""
        ### 📊 System Specs
        - **Model:** Gradient Boosting (Champion)
        - **Test ROC-AUC:** `0.8060`
        - **Brier Score:** `0.0800`
        - **Calibration:** Verified
        """)
        
        st.markdown("---")
        
        st.markdown("""
        ### 📁 Dataset Info
        - **Source:** StatsBomb Open Data
        - **Volume:** 88,013 Shots
        - **Matches:** 3,464 Unique
        - **Goal Rate:** 11.12%
        - **Attribution:** CC BY-SA 4.0
        """)
        
        st.markdown("---")
        st.caption("ShotIQ v1.0 — Machine Learning xG Analytics Platform")


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load the full deduplicated and cleaned dataset."""
    if not DATA_PATH.exists():
        st.warning("⚠️ **Dataset Not Found on Disk.**\n\nTo download and prepare the zero-leakage StatsBomb dataset, please run in your terminal:\n```bash\npython src/data_loader.py\n```")
        st.stop()
    df = pd.read_parquet(DATA_PATH)
    return df


@st.cache_resource
def load_models() -> Tuple[Any, Dict[str, Any]]:
    """Load the champion model pipeline and all trained pipelines."""
    best_path = MODELS_DIR / "best_model.joblib"
    all_path = MODELS_DIR / "all_models.joblib"
    
    if not (best_path.exists() and all_path.exists()):
        st.warning("⚠️ **Trained Model Files Not Found on Disk.**\n\nTo train all four models and serialize the production pipelines, please run in your terminal:\n```bash\npython src/train.py\n```")
        st.stop()
        
    best_model = joblib.load(best_path)
    all_models = joblib.load(all_path)
    return best_model, all_models


@st.cache_data
def load_metrics() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load model performance metrics and explainability data."""
    metrics_path = MODELS_DIR / "model_metrics.json"
    exp_path = MODELS_DIR / "explainability_data.json"
    
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(exp_path, "r", encoding="utf-8") as f:
        explainability = json.load(f)
        
    return metrics, explainability


def render_kpi(col, title: str, value: str, subtitle: str = "", border_color: str = "#00FF87"):
    """Render a styled KPI card in the specified Streamlit column."""
    with col:
        st.markdown(f"""
        <div class="kpi-container" style="border-left: 4px solid {border_color};">
            <div class="kpi-title">{title}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-subtitle" style="color: {border_color};">{subtitle}</div>
        </div>
        """, unsafe_allow_html=True)
