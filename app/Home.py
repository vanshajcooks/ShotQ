"""
app/Home.py - ShotIQ Dashboard Entry Point & Persistent Navigation Shell
"""

import sys
from pathlib import Path
import streamlit as st
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_utils import (
    apply_custom_css,
    render_sidebar,
    render_page_header,
    style_plotly_fig,
    load_dataset,
    render_kpi,
    BG_SURFACE,
    BORDER_HEX,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    ACCENT_LIME,
    ACCENT_CORAL,
    ACCENT_ICE,
)


@st.cache_data(show_spinner=False)
def get_competition_stats(_df):
    return _df.groupby("competition_name", observed=True).agg(
        total_shots=("is_goal", "count"),
        goals=("is_goal", "sum"),
        conversion_rate=("is_goal", lambda x: x.mean() * 100),
    ).reset_index().sort_values("total_shots", ascending=False)


def render_overview():
    render_page_header(
        "01 / OVERVIEW",
        "Dataset Overview",
        "Shot volume, conversion baselines, and outcome distributions across 88,013 StatsBomb shots.",
    )

    df = load_dataset()

    # Inline Filter Bar
    f_col1, f_col2, f_col3 = st.columns(3)
    with f_col1:
        competitions = ["All Competitions"] + sorted(df["competition_name"].unique().tolist())
        selected_comp = st.selectbox("Competition", competitions)

    filtered_df = df if selected_comp == "All Competitions" else df[df["competition_name"] == selected_comp]

    with f_col2:
        seasons = ["All Seasons"] + sorted(filtered_df["season_name"].unique().tolist())
        selected_season = st.selectbox("Season", seasons)

    if selected_season != "All Seasons":
        filtered_df = filtered_df[filtered_df["season_name"] == selected_season]

    with f_col3:
        teams = ["All Teams"] + sorted(filtered_df["team"].unique().tolist())
        selected_team = st.selectbox("Team", teams)

    if selected_team != "All Teams":
        filtered_df = filtered_df[filtered_df["team"] == selected_team]

    # KPI Row
    total_shots = len(filtered_df)
    total_goals = int((filtered_df["is_goal"] == 1).sum())
    total_non_goals = total_shots - total_goals
    conversion_rate = (total_goals / total_shots * 100) if total_shots > 0 else 0.0
    n_competitions = filtered_df["competition_name"].nunique()
    n_matches = filtered_df["match_id"].nunique()

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
    kpi_cols = st.columns(5)
    render_kpi(kpi_cols[0], "Total Shots", f"{total_shots:,}", "Filtered sample")
    render_kpi(kpi_cols[1], "Goals Scored", f"{total_goals:,}", "Target = 1", ACCENT_LIME)
    render_kpi(kpi_cols[2], "Conversion Rate", f"{conversion_rate:.2f}%", "Baseline xG")
    render_kpi(kpi_cols[3], "Competitions", f"{n_competitions}", "Leagues & cups")
    render_kpi(kpi_cols[4], "Matches", f"{n_matches:,}", "Zero-leakage splits")

    st.markdown("<div style='height: 22px;'></div>", unsafe_allow_html=True)

    # Row 1: Outcome Split & Outcome Breakdown
    col_left, col_right = st.columns([1, 1.4], gap="medium")

    with col_left:
        st.markdown('<div class="section-label">Goal vs. Non-Goal Share</div>', unsafe_allow_html=True)
        donut_fig = go.Figure(data=[go.Pie(
            labels=["Non-Goal", "Goal"],
            values=[total_non_goals, total_goals],
            hole=0.64,
            marker=dict(colors=["#23262D", ACCENT_LIME], line=dict(color=BG_SURFACE, width=2)),
            textinfo="percent",
            hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>",
            textfont=dict(color=TEXT_PRIMARY, size=12),
        )])
        donut_fig.add_annotation(
            text=f"<b>{conversion_rate:.1f}%</b><br><span style='font-size:11px;color:#9CA3AF'>Goal Rate</span>",
            x=0.5, y=0.5, showarrow=False, font=dict(family="Syne", size=22, color=TEXT_PRIMARY)
        )
        style_plotly_fig(donut_fig, height=320, margin=dict(t=16, b=16, l=16, r=16))
        donut_fig.update_layout(
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=-0.06, xanchor="center", x=0.5, font=dict(size=12, color=TEXT_SECONDARY))
        )
        st.plotly_chart(donut_fig, use_container_width=True)

    with col_right:
        st.markdown('<div class="section-label">Shot Outcome Breakdown</div>', unsafe_allow_html=True)
        outcome_counts = filtered_df["shot_outcome_name"].value_counts().reset_index()
        outcome_counts.columns = ["Outcome", "Count"]

        color_map = {
            "Goal": ACCENT_LIME,
            "Saved": ACCENT_ICE,
            "Off T": "#525866",
            "Blocked": "#3A3F4B",
            "Wayward": "#2A2E37",
            "Post": ACCENT_CORAL,
            "Saved Off Target": ACCENT_ICE,
            "Saved to Post": ACCENT_CORAL,
        }
        bar_colors = [color_map.get(o, "#3A3F4B") for o in outcome_counts["Outcome"]]

        outcome_fig = go.Figure(go.Bar(
            x=outcome_counts["Count"],
            y=outcome_counts["Outcome"],
            orientation="h",
            marker_color=bar_colors,
            text=outcome_counts["Count"].apply(lambda v: f"{v:,}"),
            textposition="outside",
            textfont=dict(color=TEXT_SECONDARY, size=11),
            hovertemplate="%{y}: %{x:,} shots<extra></extra>",
        ))
        style_plotly_fig(outcome_fig, height=320, margin=dict(t=12, b=24, l=12, r=52))
        outcome_fig.update_layout(
            showlegend=False,
            xaxis=dict(showgrid=True, gridcolor=BORDER_HEX, zeroline=False, title=None),
            yaxis=dict(categoryorder="total ascending", title=None, showgrid=False),
        )
        st.plotly_chart(outcome_fig, use_container_width=True)

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # Row 2: Competition Volume & Conversion Rate
    st.markdown('<div class="section-label">Shot Volume & Conversion Rate by Competition</div>', unsafe_allow_html=True)
    comp_stats = get_competition_stats(df)

    comp_fig = go.Figure()
    comp_fig.add_trace(go.Bar(
        x=comp_stats["competition_name"],
        y=comp_stats["total_shots"],
        name="Total Shots",
        marker_color="#23262D",
        marker_line=dict(color="#3A3F4B", width=1),
        yaxis="y1",
        hovertemplate="%{x}<br>Shots: %{y:,}<extra></extra>",
    ))
    comp_fig.add_trace(go.Scatter(
        x=comp_stats["competition_name"],
        y=comp_stats["conversion_rate"],
        name="Conversion Rate (%)",
        mode="lines+markers",
        marker=dict(color=ACCENT_LIME, size=7),
        line=dict(color=ACCENT_LIME, width=2),
        yaxis="y2",
        hovertemplate="%{x}<br>Conversion: %{y:.2f}%<extra></extra>",
    ))

    style_plotly_fig(comp_fig, height=360, margin=dict(t=36, b=72, l=40, r=40))
    comp_fig.update_layout(
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=12, color=TEXT_SECONDARY),
        ),
        xaxis=dict(tickangle=-25, showgrid=False),
        yaxis=dict(
            title="Total Shots",
            title_font=dict(color=TEXT_SECONDARY, size=11),
            tickfont=dict(color=TEXT_SECONDARY, size=11),
            showgrid=True,
            gridcolor=BORDER_HEX,
        ),
        yaxis2=dict(
            title="Conversion Rate (%)",
            title_font=dict(color=ACCENT_LIME, size=11),
            tickfont=dict(color=ACCENT_LIME, size=11),
            overlaying="y",
            side="right",
            showgrid=False,
        ),
    )
    st.plotly_chart(comp_fig, use_container_width=True)

    st.caption("Source: StatsBomb Open Data (CC BY-SA 4.0) via ClementeH/statsbomb-open-data-shots")


# Persistent App Shell
st.set_page_config(
    page_title="ShotIQ | Expected Goals Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.session_state["_shotiq_shell"] = True
apply_custom_css()
render_sidebar()

pg = st.navigation([
    st.Page(render_overview, title="Home", url_path="home", default=True),
    st.Page("pages/1_Shot_Analysis.py", title="Shot Analysis", url_path="shot-analysis"),
    st.Page("pages/2_Model_Evaluation.py", title="Model Evaluation", url_path="model-evaluation"),
    st.Page("pages/3_Shot_Predictor.py", title="Shot Predictor", url_path="shot-predictor"),
])
pg.run()
