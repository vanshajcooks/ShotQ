"""
app/pages/1_Shot_Analysis.py - ShotIQ Page 2: Spatial & Contextual Shot Analysis

Visualizations:
1. Attacking Half-Pitch Shot Map (Goals vs Non-Goals using mplsoccer).
2. 2D Shot Density Heatmap (High-volume danger zones).
3. Empirical Distance vs Goal Conversion Rate.
4. Shooting Angle Deviation vs Goal Conversion Rate.
5. Body Part and Shot Technique breakdowns.
"""

import sys
from pathlib import Path
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from mplsoccer import VerticalPitch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_utils import apply_custom_css, render_sidebar, load_dataset


st.set_page_config(
    page_title="ShotIQ — Shot Spatial Analysis",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_custom_css()
render_sidebar()

st.markdown("""
<div style="margin-bottom: 25px;">
    <h1 style="font-size: 2.3rem; font-weight: 800; margin-bottom: 6px;">
        📍 Shot Analysis & <span style="color: #00FF87;">Pitch Geometry</span>
    </h1>
    <p style="color: #9CA3AF; font-size: 1.05rem;">
        Visualize spatial shooting clusters, conversion decay across distance and angle, and biomechanical factors.
    </p>
</div>
""", unsafe_allow_html=True)

df = load_dataset()

# -------------------------------------------------------------
# Filters
# -------------------------------------------------------------
with st.expander("⚙️ Filter Shots & Display Settings", expanded=True):
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        competitions = ["All Competitions"] + sorted(list(df["competition_name"].unique()))
        sel_comp = st.selectbox("Competition", competitions, key="sa_comp")
    with col2:
        outcome_filter = st.radio("Outcome", ["All Shots", "Goals Only", "Non-Goals Only"], horizontal=True)
    with col3:
        body_parts = ["All Body Parts"] + sorted(list(df["shot_body_part_name"].unique()))
        sel_bp = st.selectbox("Body Part", body_parts, key="sa_bp")
    with col4:
        sample_limit = st.slider("Map Display Sample", min_value=500, max_value=5000, value=2000, step=500)

filtered_df = df.copy()
if sel_comp != "All Competitions":
    filtered_df = filtered_df[filtered_df["competition_name"] == sel_comp]
if outcome_filter == "Goals Only":
    filtered_df = filtered_df[filtered_df["is_goal"] == 1]
elif outcome_filter == "Non-Goals Only":
    filtered_df = filtered_df[filtered_df["is_goal"] == 0]
if sel_bp != "All Body Parts":
    filtered_df = filtered_df[filtered_df["shot_body_part_name"] == sel_bp]

st.caption(f"Analyzing **{len(filtered_df):,}** matching shots.")

# -------------------------------------------------------------
# Pitch Maps: Shot Map & Density Heatmap
# -------------------------------------------------------------
col_pitch1, col_pitch2 = st.columns(2)

with col_pitch1:
    st.markdown("### 🏟️ Attacking Pitch Shot Map")
    
    pitch = VerticalPitch(
        pitch_type="statsbomb",
        half=True,
        pitch_color="#161B22",
        line_color="#4B5563",
        linewidth=1.5,
        goal_type="box"
    )
    fig_pitch, ax_pitch = pitch.draw(figsize=(8, 7))
    fig_pitch.patch.set_facecolor("#161B22")
    
    sample_sub = filtered_df.sample(n=min(sample_limit, len(filtered_df)), random_state=42) if len(filtered_df) > 0 else filtered_df
    
    if len(sample_sub) > 0:
        non_goals = sample_sub[sample_sub["is_goal"] == 0]
        goals = sample_sub[sample_sub["is_goal"] == 1]
        
        if len(non_goals) > 0:
            pitch.scatter(
                non_goals["x"], non_goals["y"],
                ax=ax_pitch, s=30, color="#64748B", alpha=0.35, edgecolors="none", label="Non-Goal"
            )
        if len(goals) > 0:
            pitch.scatter(
                goals["x"], goals["y"],
                ax=ax_pitch, s=80, color="#00FF87", edgecolors="#FFFFFF", linewidth=0.9,
                marker="*", alpha=0.95, label="Goal"
            )
            
    ax_pitch.legend(loc="upper left", facecolor="#1F2937", edgecolor="#30363D", fontsize=10)
    ax_pitch.set_title(f"Sample of {len(sample_sub):,} Shots", color="#FFFFFF", fontsize=12, pad=10)
    st.pyplot(fig_pitch, use_container_width=True)
    plt.close(fig_pitch)

with col_pitch2:
    st.markdown("### 🔥 Spatial Concentration Heatmap")
    
    pitch2 = VerticalPitch(
        pitch_type="statsbomb",
        half=True,
        pitch_color="#161B22",
        line_color="#4B5563",
        linewidth=1.5,
        goal_type="box"
    )
    fig_kde, ax_kde = pitch2.draw(figsize=(8, 7))
    fig_kde.patch.set_facecolor("#161B22")
    
    kde_sample = filtered_df.sample(n=min(5000, len(filtered_df)), random_state=42) if len(filtered_df) > 0 else filtered_df
    if len(kde_sample) > 50:
        try:
            pitch2.kdeplot(
                kde_sample["x"], kde_sample["y"],
                ax=ax_kde, cmap="mako", fill=True, levels=60, thresh=0.05, alpha=0.85
            )
        except Exception:
            pitch2.scatter(kde_sample["x"], kde_sample["y"], ax=ax_kde, color="#00FF87", alpha=0.1)
            
    ax_kde.set_title("High-Density Danger Zones", color="#FFFFFF", fontsize=12, pad=10)
    st.pyplot(fig_kde, use_container_width=True)
    plt.close(fig_kde)

# -------------------------------------------------------------
# Distance & Angle Decay Visualizations
# -------------------------------------------------------------
st.markdown("---")
col_g1, col_g2 = st.columns(2)

with col_g1:
    st.markdown("### 📏 Distance to Goal vs Goal Conversion")
    df_dist = df.copy()
    bins = np.arange(0, 46, 2.5)
    df_dist["dist_bin"] = pd.cut(df_dist["distance_to_goal"], bins=bins)
    grouped_dist = df_dist.groupby("dist_bin", observed=True).agg(
        total_shots=("is_goal", "count"),
        goals=("is_goal", "sum"),
        conversion_rate=("is_goal", lambda x: x.mean() * 100),
        mid_distance=("distance_to_goal", "mean")
    ).dropna().reset_index()
    
    fig_dist = go.Figure()
    fig_dist.add_trace(go.Bar(
        x=grouped_dist["mid_distance"],
        y=grouped_dist["total_shots"],
        name="Shot Volume",
        marker_color="#1E293B",
        marker_line=dict(color="#38BDF8", width=1.5),
        yaxis="y1"
    ))
    fig_dist.add_trace(go.Scatter(
        x=grouped_dist["mid_distance"],
        y=grouped_dist["conversion_rate"],
        name="Conversion Rate (%)",
        mode="lines+markers",
        marker=dict(color="#00FF87", size=7),
        line=dict(color="#00FF87", width=2.5),
        yaxis="y2"
    ))
    fig_dist.update_layout(
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        font=dict(color="#FFFFFF"),
        margin=dict(t=20, b=20, l=20, r=20),
        height=350,
        legend=dict(orientation="h", y=1.05, x=0.5, xanchor="center", bgcolor="#1F2937"),
        xaxis=dict(title="Distance to Goal (Yards)", showgrid=False),
        yaxis=dict(title="Shots Count", showgrid=True, gridcolor="#21262D"),
        yaxis2=dict(title="Conversion (%)", overlaying="y", side="right", showgrid=False),
    )
    st.plotly_chart(fig_dist, use_container_width=True)

with col_g2:
    st.markdown("### 📐 Shooting Angle Deviation vs Goal Conversion")
    df_ang = df.copy()
    ang_bins = np.arange(0, 95, 5)
    df_ang["ang_bin"] = pd.cut(df_ang["angle_to_goal"], bins=ang_bins)
    grouped_ang = df_ang.groupby("ang_bin", observed=True).agg(
        total_shots=("is_goal", "count"),
        goals=("is_goal", "sum"),
        conversion_rate=("is_goal", lambda x: x.mean() * 100),
        mid_angle=("angle_to_goal", "mean")
    ).dropna().reset_index()
    
    fig_ang = go.Figure()
    fig_ang.add_trace(go.Bar(
        x=grouped_ang["mid_angle"],
        y=grouped_ang["total_shots"],
        name="Shot Volume",
        marker_color="#1E293B",
        marker_line=dict(color="#A855F7", width=1.5),
        yaxis="y1"
    ))
    fig_ang.add_trace(go.Scatter(
        x=grouped_ang["mid_angle"],
        y=grouped_ang["conversion_rate"],
        name="Conversion Rate (%)",
        mode="lines+markers",
        marker=dict(color="#38BDF8", size=7),
        line=dict(color="#38BDF8", width=2.5),
        yaxis="y2"
    ))
    fig_ang.update_layout(
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        font=dict(color="#FFFFFF"),
        margin=dict(t=20, b=20, l=20, r=20),
        height=350,
        legend=dict(orientation="h", y=1.05, x=0.5, xanchor="center", bgcolor="#1F2937"),
        xaxis=dict(title="Angle Deviation from Center (Degrees)", showgrid=False),
        yaxis=dict(title="Shots Count", showgrid=True, gridcolor="#21262D"),
        yaxis2=dict(title="Conversion (%)", overlaying="y", side="right", showgrid=False),
    )
    st.plotly_chart(fig_ang, use_container_width=True)

# -------------------------------------------------------------
# Biomechanical Breakdowns: Body Part and Technique
# -------------------------------------------------------------
st.markdown("---")
col_b1, col_b2 = st.columns(2)

with col_b1:
    st.markdown("### 🦵 Goal Conversion by Body Part")
    bp_data = df.groupby("shot_body_part_name").agg(
        shots=("is_goal", "count"),
        conversion=("is_goal", lambda x: x.mean() * 100)
    ).reset_index().sort_values("shots", ascending=False)
    
    fig_bp = px.bar(
        bp_data,
        x="shot_body_part_name",
        y="conversion",
        text=bp_data["conversion"].apply(lambda v: f"{v:.1f}%"),
        color="shot_body_part_name",
        color_discrete_sequence=["#10B981", "#3B82F6", "#F59E0B", "#64748B"],
    )
    fig_bp.update_layout(
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        font=dict(color="#FFFFFF"),
        height=320,
        showlegend=False,
        yaxis=dict(title="Goal Conversion Rate (%)", showgrid=True, gridcolor="#21262D"),
        xaxis=dict(title="Body Part"),
    )
    st.plotly_chart(fig_bp, use_container_width=True)

with col_b2:
    st.markdown("### ⚡ Goal Conversion by Technique")
    tech_data = df.groupby("shot_technique_name").agg(
        shots=("is_goal", "count"),
        conversion=("is_goal", lambda x: x.mean() * 100)
    ).reset_index().sort_values("conversion", ascending=True)
    
    fig_tech = px.bar(
        tech_data,
        y="shot_technique_name",
        x="conversion",
        orientation="h",
        text=tech_data["conversion"].apply(lambda v: f"{v:.1f}%"),
        color="conversion",
        color_continuous_scale="Viridis",
    )
    fig_tech.update_layout(
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        font=dict(color="#FFFFFF"),
        height=320,
        coloraxis_showscale=False,
        xaxis=dict(title="Goal Conversion Rate (%)", showgrid=True, gridcolor="#21262D"),
        yaxis=dict(title="Shot Technique"),
    )
    st.plotly_chart(fig_tech, use_container_width=True)
