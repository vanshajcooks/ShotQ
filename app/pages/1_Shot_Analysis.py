"""
app/pages/1_Shot_Analysis.py - ShotIQ Spatial & Contextual Shot Analysis
"""

import io
import sys
from pathlib import Path
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from mplsoccer import VerticalPitch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_utils import (
    apply_custom_css,
    render_sidebar,
    render_page_header,
    style_plotly_fig,
    load_dataset,
    BG_SURFACE,
    BORDER_HEX,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    ACCENT_LIME,
    ACCENT_CORAL,
    ACCENT_ICE,
)

if not st.session_state.get("_shotiq_shell"):
    st.set_page_config(
        page_title="ShotIQ | Shot Analysis",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_custom_css()
    render_sidebar()

render_page_header(
    "02 / SPATIAL ANALYTICS",
    "Shot Analysis",
    "Spatial shooting distributions, geometric conversion decay, and execution context.",
)

df = load_dataset()


@st.cache_data(show_spinner=False)
def render_pitch_pngs(sel_comp: str, outcome_filter: str, sel_bp: str, sample_limit: int):
    """Render and cache both pitch visualizations as PNG bytes for instant page switches."""
    sub = df
    if sel_comp != "All Competitions":
        sub = sub[sub["competition_name"] == sel_comp]
    if outcome_filter == "Goals Only":
        sub = sub[sub["is_goal"] == 1]
    elif outcome_filter == "Non-Goals Only":
        sub = sub[sub["is_goal"] == 0]
    if sel_bp != "All Body Parts":
        sub = sub[sub["shot_body_part_name"] == sel_bp]

    # 1. Shot Map
    pitch = VerticalPitch(
        pitch_type="statsbomb",
        half=True,
        pitch_color=BG_SURFACE,
        line_color="#2E323D",
        linewidth=1.4,
        goal_type="box",
    )
    fig_pitch, ax_pitch = pitch.draw(figsize=(7.2, 5.8))
    fig_pitch.patch.set_facecolor(BG_SURFACE)

    sample_sub = sub.sample(n=min(sample_limit, len(sub)), random_state=42) if len(sub) > 0 else sub
    if len(sample_sub) > 0:
        non_goals = sample_sub[sample_sub["is_goal"] == 0]
        goals = sample_sub[sample_sub["is_goal"] == 1]
        if len(non_goals) > 0:
            pitch.scatter(
                non_goals["x"], non_goals["y"],
                ax=ax_pitch, s=22, color="#5C606B", alpha=0.30, edgecolors="none", label="Non-Goal"
            )
        if len(goals) > 0:
            pitch.scatter(
                goals["x"], goals["y"],
                ax=ax_pitch, s=62, color=ACCENT_LIME, edgecolors="#07090E", linewidth=0.8,
                marker="o", alpha=0.92, label="Goal"
            )

    ax_pitch.legend(
        loc="upper left", facecolor="#161B26", edgecolor="#2E323D",
        labelcolor=TEXT_PRIMARY, fontsize=9, frameon=True
    )
    ax_pitch.set_title(f"{len(sample_sub):,} Sampled Shots", color=TEXT_SECONDARY, fontsize=10.5, pad=8)
    buf_map = io.BytesIO()
    fig_pitch.savefig(buf_map, format="png", dpi=110, bbox_inches="tight", facecolor=BG_SURFACE)
    plt.close(fig_pitch)

    # 2. KDE Density Heatmap (2500 sample + 25 levels for fast rendering)
    pitch2 = VerticalPitch(
        pitch_type="statsbomb",
        half=True,
        pitch_color=BG_SURFACE,
        line_color="#2E323D",
        linewidth=1.4,
        goal_type="box",
    )
    fig_kde, ax_kde = pitch2.draw(figsize=(7.2, 5.8))
    fig_kde.patch.set_facecolor(BG_SURFACE)

    kde_sample = sub.sample(n=min(2500, len(sub)), random_state=42) if len(sub) > 0 else sub
    if len(kde_sample) > 50:
        try:
            pitch2.kdeplot(
                kde_sample["x"], kde_sample["y"],
                ax=ax_kde, cmap="inferno", fill=True, levels=25, thresh=0.05, alpha=0.85
            )
        except Exception:
            pitch2.scatter(kde_sample["x"], kde_sample["y"], ax=ax_kde, color=ACCENT_LIME, alpha=0.1)

    ax_kde.set_title("Shot Concentration Zones", color=TEXT_SECONDARY, fontsize=10.5, pad=8)
    buf_kde = io.BytesIO()
    fig_kde.savefig(buf_kde, format="png", dpi=110, bbox_inches="tight", facecolor=BG_SURFACE)
    plt.close(fig_kde)

    return buf_map.getvalue(), buf_kde.getvalue()


@st.cache_data(show_spinner=False)
def compute_geometry_and_execution(_df: pd.DataFrame):
    """Pre-aggregate distance, angle, body part, and technique statistics once."""
    bins = np.arange(0, 46, 2.5)
    dist_bin = pd.cut(_df["distance_to_goal"], bins=bins)
    grouped_dist = _df.groupby(dist_bin, observed=True).agg(
        total_shots=("is_goal", "count"),
        conversion_rate=("is_goal", lambda x: x.mean() * 100),
        mid_distance=("distance_to_goal", "mean"),
    ).dropna().reset_index(drop=True)

    ang_bins = np.arange(0, 95, 5)
    ang_bin = pd.cut(_df["angle_to_goal"], bins=ang_bins)
    grouped_ang = _df.groupby(ang_bin, observed=True).agg(
        total_shots=("is_goal", "count"),
        conversion_rate=("is_goal", lambda x: x.mean() * 100),
        mid_angle=("angle_to_goal", "mean"),
    ).dropna().reset_index(drop=True)

    bp_data = _df.groupby("shot_body_part_name", observed=True).agg(
        shots=("is_goal", "count"),
        conversion=("is_goal", lambda x: x.mean() * 100),
    ).reset_index().sort_values("conversion", ascending=False)

    tech_data = _df.groupby("shot_technique_name", observed=True).agg(
        shots=("is_goal", "count"),
        conversion=("is_goal", lambda x: x.mean() * 100),
    ).reset_index().sort_values("conversion", ascending=True)

    return grouped_dist, grouped_ang, bp_data, tech_data


# Inline Filter Bar
f1, f2, f3, f4 = st.columns([1.2, 1.2, 1, 1])
with f1:
    competitions = ["All Competitions"] + sorted(df["competition_name"].unique().tolist())
    sel_comp = st.selectbox("Competition", competitions, key="sa_comp")
with f2:
    outcome_filter = st.selectbox("Outcome", ["All Shots", "Goals Only", "Non-Goals Only"], key="sa_outcome")
with f3:
    body_parts = ["All Body Parts"] + sorted(df["shot_body_part_name"].unique().tolist())
    sel_bp = st.selectbox("Body Part", body_parts, key="sa_bp")
with f4:
    sample_limit = st.slider("Map Sample Size", min_value=500, max_value=5000, value=2000, step=500)

st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

map_bytes, kde_bytes = render_pitch_pngs(sel_comp, outcome_filter, sel_bp, sample_limit)

# Row 1: Pitch Maps
col_pitch1, col_pitch2 = st.columns(2, gap="medium")
with col_pitch1:
    st.markdown('<div class="section-label">Attacking Half-Pitch Shot Map</div>', unsafe_allow_html=True)
    st.image(map_bytes, use_container_width=True)

with col_pitch2:
    st.markdown('<div class="section-label">Spatial Shot Density Heatmap</div>', unsafe_allow_html=True)
    st.image(kde_bytes, use_container_width=True)

st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

grouped_dist, grouped_ang, bp_data, tech_data = compute_geometry_and_execution(df)

# Row 2: Distance & Angle Decay
col_g1, col_g2 = st.columns(2, gap="medium")

with col_g1:
    st.markdown('<div class="section-label">Distance to Goal vs. Conversion Rate</div>', unsafe_allow_html=True)
    fig_dist = go.Figure()
    fig_dist.add_trace(go.Bar(
        x=grouped_dist["mid_distance"],
        y=grouped_dist["total_shots"],
        name="Shot Volume",
        marker_color="#23262D",
        marker_line=dict(color="#3A3F4B", width=1),
        yaxis="y1",
    ))
    fig_dist.add_trace(go.Scatter(
        x=grouped_dist["mid_distance"],
        y=grouped_dist["conversion_rate"],
        name="Conversion (%)",
        mode="lines+markers",
        marker=dict(color=ACCENT_LIME, size=6),
        line=dict(color=ACCENT_LIME, width=2),
        yaxis="y2",
    ))
    style_plotly_fig(fig_dist, height=330, margin=dict(t=32, b=36, l=36, r=36))
    fig_dist.update_layout(
        legend=dict(orientation="h", y=1.08, x=0.5, xanchor="center", bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_SECONDARY, size=11)),
        xaxis=dict(title="Distance (Yards)", showgrid=False, title_font=dict(size=11, color=TEXT_SECONDARY)),
        yaxis=dict(title="Shots", showgrid=True, gridcolor=BORDER_HEX, title_font=dict(size=11, color=TEXT_SECONDARY)),
        yaxis2=dict(title="Conversion (%)", overlaying="y", side="right", showgrid=False, title_font=dict(size=11, color=ACCENT_LIME)),
    )
    st.plotly_chart(fig_dist, use_container_width=True)

with col_g2:
    st.markdown('<div class="section-label">Angle Deviation vs. Conversion Rate</div>', unsafe_allow_html=True)
    fig_ang = go.Figure()
    fig_ang.add_trace(go.Bar(
        x=grouped_ang["mid_angle"],
        y=grouped_ang["total_shots"],
        name="Shot Volume",
        marker_color="#23262D",
        marker_line=dict(color="#3A3F4B", width=1),
        yaxis="y1",
    ))
    fig_ang.add_trace(go.Scatter(
        x=grouped_ang["mid_angle"],
        y=grouped_ang["conversion_rate"],
        name="Conversion (%)",
        mode="lines+markers",
        marker=dict(color=ACCENT_CORAL, size=6),
        line=dict(color=ACCENT_CORAL, width=2),
        yaxis="y2",
    ))
    style_plotly_fig(fig_ang, height=330, margin=dict(t=32, b=36, l=36, r=36))
    fig_ang.update_layout(
        legend=dict(orientation="h", y=1.08, x=0.5, xanchor="center", bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT_SECONDARY, size=11)),
        xaxis=dict(title="Angle Deviation (Degrees)", showgrid=False, title_font=dict(size=11, color=TEXT_SECONDARY)),
        yaxis=dict(title="Shots", showgrid=True, gridcolor=BORDER_HEX, title_font=dict(size=11, color=TEXT_SECONDARY)),
        yaxis2=dict(title="Conversion (%)", overlaying="y", side="right", showgrid=False, title_font=dict(size=11, color=ACCENT_CORAL)),
    )
    st.plotly_chart(fig_ang, use_container_width=True)

st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

# Row 3: Body Part & Technique
col_b1, col_b2 = st.columns(2, gap="medium")

with col_b1:
    st.markdown('<div class="section-label">Conversion Rate by Body Part</div>', unsafe_allow_html=True)
    fig_bp = go.Figure(go.Bar(
        x=bp_data["shot_body_part_name"],
        y=bp_data["conversion"],
        text=bp_data["conversion"].apply(lambda v: f"{v:.1f}%"),
        textposition="outside",
        textfont=dict(color=TEXT_SECONDARY, size=11),
        marker_color=[ACCENT_LIME, ACCENT_ICE, ACCENT_CORAL, "#525866"][:len(bp_data)],
        hovertemplate="%{x}: %{y:.2f}%<extra></extra>",
    ))
    style_plotly_fig(fig_bp, height=300, margin=dict(t=24, b=36, l=36, r=20))
    fig_bp.update_layout(
        showlegend=False,
        yaxis=dict(title="Conversion (%)", showgrid=True, gridcolor=BORDER_HEX, range=[0, bp_data["conversion"].max() * 1.25]),
        xaxis=dict(title=None, showgrid=False),
    )
    st.plotly_chart(fig_bp, use_container_width=True)

with col_b2:
    st.markdown('<div class="section-label">Conversion Rate by Technique</div>', unsafe_allow_html=True)
    fig_tech = go.Figure(go.Bar(
        y=tech_data["shot_technique_name"],
        x=tech_data["conversion"],
        orientation="h",
        text=tech_data["conversion"].apply(lambda v: f"{v:.1f}%"),
        textposition="outside",
        textfont=dict(color=TEXT_SECONDARY, size=11),
        marker_color=ACCENT_ICE,
        hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
    ))
    style_plotly_fig(fig_tech, height=300, margin=dict(t=24, b=36, l=20, r=48))
    fig_tech.update_layout(
        showlegend=False,
        xaxis=dict(title="Conversion (%)", showgrid=True, gridcolor=BORDER_HEX, range=[0, tech_data["conversion"].max() * 1.22]),
        yaxis=dict(title=None, showgrid=False),
    )
    st.plotly_chart(fig_tech, use_container_width=True)
