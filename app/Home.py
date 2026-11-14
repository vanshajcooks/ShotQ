"""
app/Home.py - ShotIQ Dashboard Entry Point & Page 1: Overview

Provides:
- Executive summary of the 88,013 StatsBomb shot dataset.
- Real-time interactive KPI metric cards.
- Interactive Plotly visualizations for goal conversion, competition breakdown, and shot outcomes.
- Multi-dimensional filters (Competition, Season, Team).
- Project background and dataset attribution.
"""

import sys
from pathlib import Path
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_utils import apply_custom_css, render_sidebar, load_dataset, render_kpi


st.set_page_config(
    page_title="ShotIQ — Football Shot Probability Analytics",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_custom_css()
render_sidebar()

# -------------------------------------------------------------
# Header
# -------------------------------------------------------------
st.markdown("""
<div style="margin-bottom: 25px;">
    <h1 style="font-size: 2.5rem; font-weight: 800; margin-bottom: 6px;">
        ⚽ ShotIQ — <span style="color: #00FF87;">Dataset Overview</span>
    </h1>
    <p style="color: #9CA3AF; font-size: 1.05rem; max-width: 900px;">
        Explore the statistical characteristics, outcome distributions, and league-level patterns of 
        over <strong>88,000 professional football shots</strong> from the StatsBomb Open Dataset.
    </p>
</div>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# Data Loading & Filters
# -------------------------------------------------------------
df = load_dataset()

with st.expander("🔍 Filter Dataset", expanded=False):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        competitions = ["All Competitions"] + sorted(list(df["competition_name"].unique()))
        selected_comp = st.selectbox("Competition", competitions)
        
    filtered_df = df if selected_comp == "All Competitions" else df[df["competition_name"] == selected_comp]
    
    with col2:
        seasons = ["All Seasons"] + sorted(list(filtered_df["season_name"].unique()))
        selected_season = st.selectbox("Season", seasons)
        
    if selected_season != "All Seasons":
        filtered_df = filtered_df[filtered_df["season_name"] == selected_season]
        
    with col3:
        teams = ["All Teams"] + sorted(list(filtered_df["team"].unique()))
        selected_team = st.selectbox("Team", teams)
        
    if selected_team != "All Teams":
        filtered_df = filtered_df[filtered_df["team"] == selected_team]

st.caption(f"Showing **{len(filtered_df):,}** shots matching filter criteria.")

# -------------------------------------------------------------
# KPI Cards
# -------------------------------------------------------------
total_shots = len(filtered_df)
total_goals = int((filtered_df["is_goal"] == 1).sum())
total_non_goals = total_shots - total_goals
conversion_rate = (total_goals / total_shots * 100) if total_shots > 0 else 0.0
n_competitions = filtered_df["competition_name"].nunique()
n_matches = filtered_df["match_id"].nunique()

kpi_cols = st.columns(5)
render_kpi(kpi_cols[0], "Total Shots", f"{total_shots:,}", "Shot events analyzed", "#38BDF8")
render_kpi(kpi_cols[1], "Total Goals", f"{total_goals:,}", "Successful conversions", "#00FF87")
render_kpi(kpi_cols[2], "Conversion Rate", f"{conversion_rate:.2f}%", "Overall shot efficiency", "#F59E0B")
render_kpi(kpi_cols[3], "Competitions", f"{n_competitions}", "Leagues & tournaments", "#A855F7")
render_kpi(kpi_cols[4], "Unique Matches", f"{n_matches:,}", "Zero-leakage audited", "#10B981")

# -------------------------------------------------------------
# Visualizations Row 1: Goal Distribution & Outcome Breakdown
# -------------------------------------------------------------
col_left, col_right = st.columns([1, 1])

with col_left:
    st.markdown("### 🎯 Shot Outcome Proportion")
    donut_fig = go.Figure(data=[go.Pie(
        labels=["Non-Goal (Saved/Missed/Blocked)", "Goal (Scored)"],
        values=[total_non_goals, total_goals],
        hole=0.55,
        marker=dict(colors=["#1E293B", "#00FF87"], line=dict(color="#0E1117", width=2)),
        textinfo="percent+label",
        hoverinfo="label+value+percent",
        textfont=dict(color="#FFFFFF", size=13),
    )])
    donut_fig.update_layout(
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        showlegend=False,
        margin=dict(t=20, b=20, l=20, r=20),
        height=320,
    )
    st.plotly_chart(donut_fig, use_container_width=True)

with col_right:
    st.markdown("### 📋 Shot Outcome Breakdown")
    outcome_counts = filtered_df["shot_outcome_name"].value_counts().reset_index()
    outcome_counts.columns = ["Outcome", "Count"]
    
    outcome_fig = px.bar(
        outcome_counts,
        x="Count",
        y="Outcome",
        orientation="h",
        color="Outcome",
        color_discrete_sequence=["#00FF87", "#38BDF8", "#F59E0B", "#EF4444", "#A855F7", "#64748B"],
    )
    outcome_fig.update_layout(
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        font=dict(color="#FFFFFF"),
        margin=dict(t=20, b=20, l=20, r=20),
        height=320,
        showlegend=False,
        xaxis=dict(showgrid=True, gridcolor="#21262D"),
        yaxis=dict(categoryorder="total ascending"),
    )
    st.plotly_chart(outcome_fig, use_container_width=True)

# -------------------------------------------------------------
# Visualizations Row 2: Competitions Breakdown
# -------------------------------------------------------------
st.markdown("### 🏆 Shots and Conversion Rates by Competition")
comp_stats = df.groupby("competition_name").agg(
    total_shots=("is_goal", "count"),
    goals=("is_goal", "sum"),
    conversion_rate=("is_goal", lambda x: x.mean() * 100)
).reset_index().sort_values("total_shots", ascending=False)

comp_fig = go.Figure()
comp_fig.add_trace(go.Bar(
    x=comp_stats["competition_name"],
    y=comp_stats["total_shots"],
    name="Total Shots",
    marker_color="#1E293B",
    marker_line=dict(color="#38BDF8", width=1.5),
    yaxis="y1"
))
comp_fig.add_trace(go.Scatter(
    x=comp_stats["competition_name"],
    y=comp_stats["conversion_rate"],
    name="Conversion Rate (%)",
    marker=dict(color="#00FF87", size=9),
    line=dict(color="#00FF87", width=2.5),
    yaxis="y2"
))

comp_fig.update_layout(
    paper_bgcolor="#161B22",
    plot_bgcolor="#161B22",
    font=dict(color="#FFFFFF"),
    margin=dict(t=30, b=80, l=30, r=30),
    height=400,
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="right",
        x=1,
        bgcolor="#1F2937",
        bordercolor="#30363D"
    ),
    xaxis=dict(tickangle=-30, showgrid=False),
    yaxis=dict(
        title="Total Shots",
        title_font=dict(color="#38BDF8"),
        tickfont=dict(color="#38BDF8"),
        showgrid=True,
        gridcolor="#21262D"
    ),
    yaxis2=dict(
        title="Goal Conversion Rate (%)",
        title_font=dict(color="#00FF87"),
        tickfont=dict(color="#00FF87"),
        overlaying="y",
        side="right",
        showgrid=False
    ),
)
st.plotly_chart(comp_fig, use_container_width=True)

# -------------------------------------------------------------
# Attribution & Methodology Note
# -------------------------------------------------------------
st.markdown("""
---
<div style="background-color: #161B22; border: 1px solid #30363D; border-radius: 8px; padding: 15px 20px; font-size: 0.85rem; color: #9CA3AF;">
    <strong style="color: #FFFFFF;">Dataset Attribution & Licensing:</strong><br>
    Data sourced from the <em>StatsBomb Open Data repository</em>, curated by ClementeH on Hugging Face (<code>ClementeH/statsbomb-open-data-shots</code>).
    Released under the Creative Commons Attribution-ShareAlike 4.0 International license (CC BY-SA 4.0).
    ShotIQ maintains match-group-aware partitioning across all 3,464 matches to eliminate data leakage.
</div>
""", unsafe_allow_html=True)
