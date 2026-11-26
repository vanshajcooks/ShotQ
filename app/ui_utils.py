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

# Midnight Obsidian & Electric Volt Palette
BG_CANVAS = "#07090E"
BG_SURFACE = "#0F131C"
BG_ELEVATED = "#161B26"
BORDER_SUBTLE = "rgba(255, 255, 255, 0.08)"
BORDER_HEX = "#1E2430"
TEXT_PRIMARY = "#F5F2EB"
TEXT_SECONDARY = "#9CA3AF"
TEXT_MUTED = "#6B7280"
ACCENT_LIME = "#D4FF33"
ACCENT_CORAL = "#FF4D4D"
ACCENT_ICE = "#38BDF8"
ACCENT_AMBER = "#FFB020"


def apply_custom_css():
    """Injects bespoke Awwwards-inspired typography, atmospheric depth, animations, and navbar styling."""
    st.markdown(
        '<link rel="preconnect" href="https://fonts.googleapis.com">'
        '<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link href="https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400..700;1,9..40,400..700&family=IBM+Plex+Mono:wght@400;500;600&family=Syne:wght@600;700;800&display=swap" rel="stylesheet">',
        unsafe_allow_html=True,
    )
    st.html(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400..700;1,9..40,400..700&family=IBM+Plex+Mono:wght@400;500;600&family=Syne:wght@600;700;800&display=swap');

@keyframes fadeSlideUp {{
    from {{
        opacity: 0;
        transform: translateY(10px);
    }}
    to {{
        opacity: 1;
        transform: translateY(0);
    }}
}}

/* Global Typography Override across every Streamlit widget and container */
html, body, .stApp, [class*="css"],
.stMarkdown, .stMarkdown p, .stMarkdown li, .stMarkdown span,
div[data-testid="stWidgetLabel"] p,
div[data-baseweb="select"] *,
div[data-baseweb="popover"] *,
button, input, textarea, label,
[data-testid="stSidebarNav"] a span {{
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: {TEXT_PRIMARY};
}}

.stApp {{
    background:
        radial-gradient(ellipse 75% 45% at 88% -5%, rgba(212, 255, 51, 0.055), transparent 60%),
        radial-gradient(ellipse 55% 40% at 8% 100%, rgba(56, 189, 248, 0.04), transparent 55%),
        {BG_CANVAS} !important;
}}

/* Display Font: Syne */
h1, h2, h3, .kpi-val, .page-title, .brand-wordmark, .xg-hero-val {{
    font-family: 'Syne', sans-serif !important;
}}

/* Telemetry Mono Font: IBM Plex Mono */
.mono, code, .kpi-label, .section-label, .page-eyebrow,
[data-testid="stSidebarNav"]::before {{
    font-family: 'IBM Plex Mono', monospace !important;
    font-variant-numeric: tabular-nums;
}}

.block-container {{
    padding-top: 3.5rem;
    padding-bottom: 3rem;
    max-width: 1380px;
}}

/* Sidebar & Navigation Rail */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #0B0E16 0%, #07090E 100%) !important;
    border-right: 1px solid {BORDER_SUBTLE} !important;
}}
section[data-testid="stSidebar"] div[data-testid="stSidebarContent"] {{
    display: flex !important;
    flex-direction: column !important;
    height: 100% !important;
}}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] {{
    padding-top: 1.5rem;
    flex-shrink: 0;
}}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"]::before {{
    content: "NAVIGATION";
    display: block;
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.16em;
    color: {TEXT_MUTED};
    padding: 0 18px 10px 18px;
}}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a {{
    border-radius: 8px;
    margin: 3px 12px;
    padding: 9px 14px;
    font-size: 0.88rem;
    font-weight: 500;
    color: {TEXT_SECONDARY} !important;
    border-left: 2px solid transparent;
    transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
}}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a:hover {{
    background-color: rgba(255, 255, 255, 0.04) !important;
    color: {TEXT_PRIMARY} !important;
    transform: translateX(3px);
}}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] {{
    background: linear-gradient(90deg, rgba(212, 255, 51, 0.12) 0%, rgba(212, 255, 51, 0.02) 100%) !important;
    border-left: 2px solid {ACCENT_LIME} !important;
    color: {TEXT_PRIMARY} !important;
}}
section[data-testid="stSidebar"] [data-testid="stSidebarNav"] a[aria-current="page"] span {{
    color: {ACCENT_LIME} !important;
    font-weight: 600 !important;
}}
section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {{
    margin-top: auto !important;
    padding: 0.75rem 1rem 1.25rem 1rem !important;
}}

/* Editorial Masthead */
.page-header {{
    border-bottom: 1px solid {BORDER_SUBTLE};
    padding-bottom: 1.25rem;
    margin-bottom: 1.75rem;
    animation: fadeSlideUp 0.4s cubic-bezier(0.16, 1, 0.3, 1) both;
}}
.page-eyebrow {{
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.16em;
    color: {ACCENT_LIME};
    margin-bottom: 0.45rem;
}}
.page-title {{
    font-size: 2.35rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    color: {TEXT_PRIMARY};
    margin: 0;
    line-height: 1.08;
}}
.page-subtitle {{
    color: {TEXT_SECONDARY};
    font-size: 0.96rem;
    margin-top: 0.5rem;
    margin-bottom: 0;
    max-width: 700px;
    line-height: 1.5;
}}

/* Section Labels */
.section-label {{
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: {TEXT_SECONDARY};
    margin-bottom: 0.85rem;
}}

/* Glassmorphic KPI Cards */
.kpi-card {{
    background: linear-gradient(180deg, rgba(22, 27, 38, 0.78) 0%, rgba(13, 17, 25, 0.92) 100%);
    backdrop-filter: blur(12px);
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 10px;
    padding: 18px 20px;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.28);
    transition: transform 0.25s cubic-bezier(0.16, 1, 0.3, 1), border-color 0.25s ease;
    animation: fadeSlideUp 0.5s cubic-bezier(0.16, 1, 0.3, 1) both;
}}
.kpi-card:hover {{
    transform: translateY(-2px);
    border-color: rgba(212, 255, 51, 0.28);
}}
.kpi-label {{
    color: {TEXT_MUTED};
    font-size: 0.68rem;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    margin-bottom: 8px;
}}
.kpi-val {{
    color: {TEXT_PRIMARY};
    font-size: 1.9rem;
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

/* Elevated Cards for Predictor */
.glass-card {{
    background: linear-gradient(180deg, rgba(22, 27, 38, 0.82) 0%, rgba(13, 17, 25, 0.95) 100%);
    backdrop-filter: blur(14px);
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 12px;
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.35);
    animation: fadeSlideUp 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
}}
.consensus-card {{
    background: linear-gradient(180deg, rgba(22, 27, 38, 0.72) 0%, rgba(13, 17, 25, 0.90) 100%);
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 8px;
    transition: border-color 0.2s ease, transform 0.2s ease;
}}
.consensus-card:hover {{
    border-color: rgba(212, 255, 51, 0.3);
    transform: translateY(-1px);
}}

/* GitHub Link Button pinned at sidebar bottom */
.github-link {{
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 8px;
    width: 100%;
    padding: 9px 14px;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid {BORDER_SUBTLE};
    border-radius: 8px;
    color: {TEXT_PRIMARY} !important;
    text-decoration: none !important;
    font-size: 0.82rem;
    font-weight: 500;
    transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
}}
.github-link:hover {{
    background: rgba(212, 255, 51, 0.08);
    border-color: {ACCENT_LIME};
    color: {ACCENT_LIME} !important;
    transform: translateY(-1px);
}}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {{
    gap: 16px;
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
<div style="border-top: 1px solid {BORDER_SUBTLE}; padding-top: 14px;">
    <div style="display: flex; align-items: baseline; justify-content: space-between; margin-bottom: 10px;">
        <span class="brand-wordmark" style="font-size: 1.15rem; font-weight: 700; letter-spacing: -0.03em; color: {TEXT_PRIMARY};">
            SHOT<span style="color: {ACCENT_LIME};">IQ</span>
        </span>
        <span class="mono" style="font-size: 0.66rem; color: {TEXT_MUTED}; letter-spacing: 0.08em;">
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
    """Applies Midnight Obsidian & Electric Volt styling to Plotly figures."""
    if margin is None:
        margin = dict(t=24, b=28, l=28, r=24)
    fig.update_layout(
        paper_bgcolor=BG_SURFACE,
        plot_bgcolor=BG_SURFACE,
        font=dict(family="DM Sans, sans-serif", color=TEXT_PRIMARY, size=12),
        height=height,
        margin=margin,
        hoverlabel=dict(bgcolor=BG_ELEVATED, bordercolor=BORDER_HEX, font_color=TEXT_PRIMARY),
    )
    return fig


UI_DATASET_COLS = [
    "competition_name",
    "season_name",
    "team",
    "match_id",
    "is_goal",
    "shot_outcome_name",
    "shot_body_part_name",
    "shot_technique_name",
    "x",
    "y",
    "distance_to_goal",
    "angle_to_goal",
]


@st.cache_data(show_spinner=False)
def load_dataset() -> pd.DataFrame:
    """Load only dashboard-required columns from the cleaned dataset."""
    if not DATA_PATH.exists():
        st.warning("Dataset not found on disk. Run `python src/data_loader.py` to download and prepare the data.")
        st.stop()
    return pd.read_parquet(DATA_PATH, columns=UI_DATASET_COLS)


@st.cache_resource(show_spinner=False)
def load_models() -> Tuple[Any, Dict[str, Any]]:
    """Load the champion model pipeline and all trained pipelines."""
    best_path = MODELS_DIR / "best_model.joblib"
    all_path = MODELS_DIR / "all_models.joblib"

    if not (best_path.exists() and all_path.exists()):
        st.warning("Trained model files not found on disk. Run `python src/train.py` to train the models.")
        st.stop()

    return joblib.load(best_path), joblib.load(all_path)


@st.cache_data(show_spinner=False)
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
    """Render a glassmorphic KPI card in the specified Streamlit column."""
    with col:
        sub_html = f'<div class="kpi-sub">{subtitle}</div>' if subtitle else ""
        st.html(f"""
<div class="kpi-card">
    <div class="kpi-label">{title}</div>
    <div class="kpi-val" style="color: {value_color};">{value}</div>
    {sub_html}
</div>
""")
