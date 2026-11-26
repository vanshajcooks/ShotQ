"""
app/ui_utils.py - ShotIQ Shared UI Components, Styling, and Data Loaders
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, Tuple
import pandas as pd
import joblib
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_full.parquet"
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"
GITHUB_URL = "https://github.com/vanshajcooks/ShotQ"

# Editorial Carbon & Acid Lime Palette
BG_CANVAS = "#0C0D0F"
BG_SURFACE = "#14161A"
BG_ELEVATED = "#1B1E24"
BORDER_SUBTLE = "#23262D"
TEXT_PRIMARY = "#F4F3EF"
TEXT_SECONDARY = "#9498A3"
TEXT_MUTED = "#5C606B"
ACCENT_LIME = "#C8F550"
ACCENT_CORAL = "#FF5A36"
ACCENT_ICE = "#7DD3FC"
ACCENT_AMBER = "#FBBF24"


def apply_custom_css():
    """Injects editorial sports analytics typography, layout, and color styling."""
    st.html(f"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap" rel="stylesheet">
<style>
html, body, .stApp, [class*="css"] {{
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    background-color: {BG_CANVAS};
    color: {TEXT_PRIMARY};
}}
h1, h2, h3, .kpi-val, .page-title, .brand-wordmark {{
    font-family: 'Space Grotesk', sans-serif !important;
}}
.mono, code, .kpi-label, .section-label, .page-eyebrow {{
    font-family: 'JetBrains Mono', monospace !important;
    font-variant-numeric: tabular-nums;
}}
.block-container {{
    padding-top: 3.5rem;
    padding-bottom: 3rem;
    max-width: 1380px;
}}
section[data-testid="stSidebar"] {{
    background-color: #0F1014;
    border-right: 1px solid {BORDER_SUBTLE};
}}
section[data-testid="stSidebar"] div[data-testid="stSidebarContent"] {{
    display: flex !important;
    flex-direction: column !important;
    height: 100vh !important;
}}
section[data-testid="stSidebar"] div[data-testid="stSidebarNav"] {{
    padding-top: 1.25rem;
    flex-shrink: 0;
}}
section[data-testid="stSidebar"] div[data-testid="stSidebarNav"] a {{
    border-radius: 6px;
    margin: 2px 10px;
    padding: 6px 10px;
    font-size: 0.88rem;
    font-weight: 500;
    color: {TEXT_SECONDARY};
}}
section[data-testid="stSidebar"] div[data-testid="stSidebarNav"] a:hover {{
    background-color: {BG_ELEVATED};
    color: {TEXT_PRIMARY};
}}
section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {{
    margin-top: auto !important;
    padding: 1rem 1rem 1.25rem 1rem !important;
}}
.page-header {{
    border-bottom: 1px solid {BORDER_SUBTLE};
    padding-bottom: 1.25rem;
    margin-bottom: 1.75rem;
}}
.page-eyebrow {{
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: {ACCENT_LIME};
    margin-bottom: 0.45rem;
}}
.page-title {{
    font-size: 2.2rem;
    font-weight: 700;
    letter-spacing: -0.035em;
    color: {TEXT_PRIMARY};
    margin: 0;
    line-height: 1.1;
}}
.page-subtitle {{
    color: {TEXT_SECONDARY};
    font-size: 0.95rem;
    margin-top: 0.45rem;
    margin-bottom: 0;
    max-width: 680px;
}}
.section-label {{
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: {TEXT_SECONDARY};
    margin-bottom: 0.75rem;
}}
.kpi-card {{
    background-color: {BG_SURFACE};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
    padding: 18px 20px;
    transition: border-color 0.15s ease;
}}
.kpi-card:hover {{
    border-color: #323640;
}}
.kpi-label {{
    color: {TEXT_MUTED};
    font-size: 0.7rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 8px;
}}
.kpi-val {{
    color: {TEXT_PRIMARY};
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.1;
    font-variant-numeric: tabular-nums;
}}
.kpi-sub {{
    color: {TEXT_SECONDARY};
    font-size: 0.78rem;
    margin-top: 6px;
}}
.github-link {{
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    width: 100%;
    padding: 9px 14px;
    background-color: {BG_SURFACE};
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 6px;
    color: {TEXT_PRIMARY} !important;
    text-decoration: none !important;
    font-size: 0.82rem;
    font-weight: 500;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}}
.github-link:hover {{
    background-color: {BG_ELEVATED};
    border-color: {ACCENT_LIME};
    color: {ACCENT_LIME} !important;
}}
.stTabs [data-baseweb="tab-list"] {{
    gap: 12px;
    border-bottom: 1px solid {BORDER_SUBTLE};
}}
.stTabs [data-baseweb="tab"] {{
    padding: 8px 4px;
    font-size: 0.86rem;
    font-weight: 500;
    color: {TEXT_SECONDARY};
}}
.stTabs [aria-selected="true"] {{
    color: {ACCENT_LIME} !important;
}}
footer {{visibility: hidden;}}
</style>
""")


def render_sidebar():
    """Renders the ShotIQ footer wordmark and GitHub link pinned to the bottom of the sidebar."""
    with st.sidebar:
        st.html(f"""
<div style="border-top: 1px solid {BORDER_SUBTLE}; padding-top: 16px;">
    <div style="display: flex; align-items: baseline; justify-content: space-between; margin-bottom: 12px;">
        <span class="brand-wordmark" style="font-size: 1.15rem; font-weight: 700; letter-spacing: -0.03em; color: {TEXT_PRIMARY};">
            SHOT<span style="color: {ACCENT_LIME};">IQ</span>
        </span>
        <span class="mono" style="font-size: 0.68rem; color: {TEXT_MUTED}; letter-spacing: 0.06em;">
            v1.0
        </span>
    </div>
    <a class="github-link" href="{GITHUB_URL}" target="_blank" rel="noopener noreferrer">
        <svg height="15" width="15" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
            <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z"></path>
        </svg>
        GitHub Repository
    </a>
</div>
""")


def render_page_header(eyebrow: str, title: str, subtitle: str):
    """Renders an editorial masthead header for each page."""
    st.html(f"""
<div class="page-header">
    <div class="page-eyebrow">{eyebrow}</div>
    <h1 class="page-title">{title}</h1>
    <p class="page-subtitle">{subtitle}</p>
</div>
""")


def style_plotly_fig(fig, height: int = 340, margin: dict = None):
    """Applies editorial Carbon & Acid Lime styling to Plotly figures."""
    if margin is None:
        margin = dict(t=24, b=28, l=28, r=24)
    fig.update_layout(
        paper_bgcolor=BG_SURFACE,
        plot_bgcolor=BG_SURFACE,
        font=dict(family="Plus Jakarta Sans, sans-serif", color=TEXT_PRIMARY, size=12),
        height=height,
        margin=margin,
        hoverlabel=dict(bgcolor=BG_ELEVATED, bordercolor=BORDER_SUBTLE, font_color=TEXT_PRIMARY),
    )
    return fig


@st.cache_data
def load_dataset() -> pd.DataFrame:
    """Load the full deduplicated and cleaned dataset."""
    if not DATA_PATH.exists():
        st.warning("Dataset not found on disk. Run `python src/data_loader.py` to download and prepare the data.")
        st.stop()
    return pd.read_parquet(DATA_PATH)


@st.cache_resource
def load_models() -> Tuple[Any, Dict[str, Any]]:
    """Load the champion model pipeline and all trained pipelines."""
    best_path = MODELS_DIR / "best_model.joblib"
    all_path = MODELS_DIR / "all_models.joblib"

    if not (best_path.exists() and all_path.exists()):
        st.warning("Trained model files not found on disk. Run `python src/train.py` to train the models.")
        st.stop()

    return joblib.load(best_path), joblib.load(all_path)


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


def render_kpi(col, title: str, value: str, subtitle: str = "", value_color: str = TEXT_PRIMARY):
    """Render a clean, hairline KPI card in the specified Streamlit column."""
    with col:
        sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
        st.html(f"""
<div class="kpi-card">
    <div class="kpi-label">{title}</div>
    <div class="kpi-val" style="color: {value_color};">{value}</div>
    {sub_html}
</div>
""")
