"""
app/pages/3_Shot_Predictor.py - ShotIQ Page 4: Interactive Shot Goal Probability Predictor

Allows users to:
1. Select pitch coordinates (X, Y) via sliders or quick landmark presets.
2. View live mplsoccer pitch rendering showing shot origin, trajectory, and goalmouth angle cone.
3. Select contextual variables (body part, technique, type, play pattern, defensive pressure).
4. Predict goal probability (xG) using the saved champion model.
5. Compare predictions across all four trained models.
6. Read qualitative difficulty ratings and tactical factor interpretations.
"""

import sys
from pathlib import Path
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from mplsoccer import VerticalPitch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_utils import apply_custom_css, render_sidebar, load_models
from src.predict import format_shot_input, predict_shot_probability, interpret_shot_quality
from src.feature_engineering import POST_BOTTOM_Y, POST_TOP_Y, GOAL_CENTER_X, GOAL_CENTER_Y


st.set_page_config(
    page_title="ShotIQ — Interactive Shot Predictor",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_custom_css()
render_sidebar()

st.markdown("""
<div style="margin-bottom: 25px;">
    <h1 style="font-size: 2.3rem; font-weight: 800; margin-bottom: 6px;">
        🔮 Interactive Shot Predictor — <span style="color: #00FF87;">Expected Goals (xG)</span>
    </h1>
    <p style="color: #9CA3AF; font-size: 1.05rem;">
        Select hypothetical shot coordinates and situational conditions to compute goal probability in real time using the saved production pipeline.
    </p>
</div>
""", unsafe_allow_html=True)

best_model, all_models = load_models()

# -------------------------------------------------------------
# Input Controls (Left Column) & Pitch Visualization (Right Column)
# -------------------------------------------------------------
col_controls, col_pitch = st.columns([1, 1], gap="large")

with col_controls:
    st.markdown("### 🎯 Shot Location & Landmark Presets")
    
    preset = st.selectbox(
        "Quick Pitch Landmark Presets",
        [
            "Custom Location",
            "Penalty Spot (12 yards, Central)",
            "6-Yard Box Center (Tap-in Range)",
            "Edge of Penalty Box (18 yards, Central)",
            "Wide Acute Angle (Inside Box, Right Wing)",
            "Long-Range Speculation (30 yards Out)",
        ]
    )
    
    # Preset coordinates
    if preset == "Penalty Spot (12 yards, Central)":
        default_x, default_y = 108.0, 40.0
        default_type = "Penalty"
    elif preset == "6-Yard Box Center (Tap-in Range)":
        default_x, default_y = 114.0, 40.0
        default_type = "Open Play"
    elif preset == "Edge of Penalty Box (18 yards, Central)":
        default_x, default_y = 102.0, 40.0
        default_type = "Open Play"
    elif preset == "Wide Acute Angle (Inside Box, Right Wing)":
        default_x, default_y = 114.0, 22.0
        default_type = "Open Play"
    elif preset == "Long-Range Speculation (30 yards Out)":
        default_x, default_y = 90.0, 40.0
        default_type = "Open Play"
    else:
        default_x, default_y = 105.0, 40.0
        default_type = "Open Play"
        
    slider_col1, slider_col2 = st.columns(2)
    with slider_col1:
        shot_x = st.slider("X Coordinate (Pitch Length)", min_value=60.0, max_value=120.0, value=default_x, step=0.5,
                           help="120 is the opponent goal line. 60 is the half-way line.")
    with slider_col2:
        shot_y = st.slider("Y Coordinate (Pitch Width)", min_value=0.0, max_value=80.0, value=default_y, step=0.5,
                           help="40 is the center of the pitch and goal center. 0 and 80 are sidelines.")
        
    st.markdown("### 📋 Situational & Execution Context")
    
    ctx_col1, ctx_col2 = st.columns(2)
    with ctx_col1:
        body_part = st.selectbox("Body Part", ["Right Foot", "Left Foot", "Head", "Other"])
        shot_technique = st.selectbox("Shot Technique", ["Normal", "Half Volley", "Volley", "Lob", "Overhead Kick", "Backheel", "Diving Header"])
        shot_type = st.selectbox("Shot Type", ["Open Play", "Free Kick", "Penalty", "Corner", "Kick Off"],
                                 index=["Open Play", "Free Kick", "Penalty", "Corner", "Kick Off"].index(default_type) if default_type in ["Open Play", "Free Kick", "Penalty", "Corner", "Kick Off"] else 0)
    with ctx_col2:
        play_pattern = st.selectbox("Tactical Play Pattern", ["Regular Play", "From Counter", "From Free Kick", "From Corner", "From Throw In", "From Goal Kick", "From Keeper", "From Kick Off", "Other"])
        under_pressure = st.selectbox("Defensive Pressure", ["No Immediate Pressure", "Under Direct Pressure"])
        pressure_val = 1 if under_pressure == "Under Direct Pressure" else 0
        
    # Format input
    input_df, calc_dist, calc_ang = format_shot_input(
        x=shot_x,
        y=shot_y,
        shot_body_part_name=body_part,
        shot_technique_name=shot_technique,
        shot_type_name=shot_type,
        play_pattern_name=play_pattern,
        under_pressure=pressure_val
    )

with col_pitch:
    st.markdown("### 🏟️ Attacking Half-Pitch Visualization")
    
    # mplsoccer pitch rendering
    pitch = VerticalPitch(
        pitch_type="statsbomb",
        half=True,
        pitch_color="#161B22",
        line_color="#4B5563",
        linewidth=1.8,
        goal_type="box"
    )
    fig, ax = pitch.draw(figsize=(8, 7.5))
    fig.patch.set_facecolor("#161B22")
    
    # 1. Trajectory line to goal center (120, 40)
    pitch.lines(
        shot_x, shot_y, GOAL_CENTER_X, GOAL_CENTER_Y,
        ax=ax, color="#00FF87", linestyle="--", linewidth=2.0, alpha=0.85, label="Trajectory to Center"
    )
    # 2. Angle cone lines to goal posts (120, 36) and (120, 44)
    pitch.lines(
        shot_x, shot_y, GOAL_CENTER_X, POST_BOTTOM_Y,
        ax=ax, color="#38BDF8", linestyle=":", linewidth=1.5, alpha=0.6, label="Goalmouth Cone"
    )
    pitch.lines(
        shot_x, shot_y, GOAL_CENTER_X, POST_TOP_Y,
        ax=ax, color="#38BDF8", linestyle=":", linewidth=1.5, alpha=0.6
    )
    # 3. Shot Origin Marker
    pitch.scatter(
        shot_x, shot_y,
        ax=ax, s=250, color="#00FF87", edgecolors="#FFFFFF", linewidth=2.0, zorder=5
    )
    
    # Annotation on the pitch
    ax.annotate(
        f"Selected Shot\nDist: {calc_dist:.1f} yd | Angle: {calc_ang:.1f}°",
        xy=(shot_y, shot_x),
        xytext=(0, -25), textcoords="offset points",
        ha="center", va="top",
        color="#FFFFFF", fontsize=10, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#1F2937", ec="#00FF87", lw=1.2)
    )
    
    ax.legend(loc="upper left", facecolor="#1F2937", edgecolor="#30363D", fontsize=10)
    ax.set_title("Attacking Half Pitch (Goal at Top)", color="#FFFFFF", fontsize=12, pad=10)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# -------------------------------------------------------------
# Prediction Execution & Results Output
# -------------------------------------------------------------
st.markdown("---")
st.markdown("## 📊 Prediction Output & Expected Goals (xG)")

# Execute inference
pred_prob = predict_shot_probability(best_model, input_df)
pred_pct = pred_prob * 100.0
quality = interpret_shot_quality(pred_prob, calc_dist, calc_ang, body_part, pressure_val, shot_type)

res_col1, res_col2 = st.columns([1, 1], gap="large")

with res_col1:
    st.markdown(f"""
    <div style="background-color: #161B22; border: 2px solid {quality['color']}; border-radius: 12px; padding: 24px; text-align: center;">
        <div style="color: #9CA3AF; font-size: 0.95rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em;">
            Predicted Goal Probability (xG)
        </div>
        <div style="font-size: 4rem; font-weight: 900; color: {quality['color']}; margin: 8px 0; line-height: 1;">
            {pred_pct:.1f}%
        </div>
        <div style="font-size: 1.25rem; font-weight: 700; color: #FFFFFF; margin-bottom: 6px;">
            {quality['tier']}
        </div>
        <div style="color: #9CA3AF; font-size: 0.9rem; line-height: 1.4;">
            {quality['summary']}
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    # Progress visualizer
    st.progress(min(1.0, max(0.0, pred_prob)))

with res_col2:
    st.markdown("### 📋 Shot Context Summary & Key Drivers")
    
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.metric("Distance to Goal", f"{calc_dist:.1f} yards")
        st.metric("Body Part", body_part)
        st.metric("Defensive Pressure", "Yes" if pressure_val == 1 else "No")
    with col_m2:
        st.metric("Angle Deviation", f"{calc_ang:.1f}°")
        st.metric("Shot Technique", shot_technique)
        st.metric("Shot Type", shot_type)
        
    st.markdown("#### 🔍 Tactical Insights:")
    for f in quality["factors"]:
        st.markdown(f"- {f}")

# -------------------------------------------------------------
# Cross-Model Probability Comparison
# -------------------------------------------------------------
st.markdown("---")
st.markdown("### ⚖️ Multi-Model Consensus Comparison")
st.caption("Compare how all four trained machine learning algorithms estimate the exact same shot opportunity:")

model_preds = {}
for m_name, pipe in all_models.items():
    model_preds[m_name] = predict_shot_probability(pipe, input_df) * 100.0

cmp_cols = st.columns(4)
for i, (m_name, p_val) in enumerate(model_preds.items()):
    is_champion = (m_name == "Gradient Boosting")
    border = "#00FF87" if is_champion else "#30363D"
    badge = " ⭐ (Champion)" if is_champion else ""
    with cmp_cols[i]:
        st.markdown(f"""
        <div style="background-color: #161B22; border: 1px solid {border}; border-radius: 8px; padding: 14px; text-align: center;">
            <div style="color: #9CA3AF; font-size: 0.8rem; font-weight: 600; text-transform: uppercase;">
                {m_name}{badge}
            </div>
            <div style="font-size: 1.8rem; font-weight: 800; color: #FFFFFF; margin: 4px 0;">
                {p_val:.1f}%
            </div>
            <div style="color: {border}; font-size: 0.75rem;">
                xG Estimate
            </div>
        </div>
        """, unsafe_allow_html=True)

# -------------------------------------------------------------
# Reminder Notice
# -------------------------------------------------------------
st.info("""
📌 **Analytical Disclaimer:** Expected Goals (xG) is a probabilistic expectation based on thousands of historical shots with similar spatial and contextual characteristics. It does not dictate guaranteed outcomes on any individual shot.
""")
