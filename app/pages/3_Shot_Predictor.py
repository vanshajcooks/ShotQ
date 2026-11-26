"""
app/pages/3_Shot_Predictor.py - ShotIQ Interactive Shot Goal Probability Predictor
"""

import sys
from pathlib import Path
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mplsoccer import VerticalPitch

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_utils import (
    apply_custom_css,
    render_sidebar,
    render_page_header,
    load_models,
    BG_SURFACE,
    BORDER_SUBTLE,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    TEXT_MUTED,
    ACCENT_LIME,
    ACCENT_CORAL,
    ACCENT_ICE,
    ACCENT_AMBER,
)
from src.predict import format_shot_input, predict_shot_probability, interpret_shot_quality
from src.feature_engineering import POST_BOTTOM_Y, POST_TOP_Y, GOAL_CENTER_X, GOAL_CENTER_Y

st.set_page_config(
    page_title="ShotIQ | Shot Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_css()
render_sidebar()

render_page_header(
    "04 / LIVE INFERENCE",
    "Shot Predictor",
    "Configure pitch coordinates and match context to compute Expected Goals (xG) in real time.",
)

best_model, all_models = load_models()

# Quick Scenario Pills across the top
PRESETS = {
    "Custom": (105.0, 40.0, "Open Play"),
    "Penalty Spot": (108.0, 40.0, "Penalty"),
    "6-Yard Box": (114.0, 40.0, "Open Play"),
    "Edge of Box": (102.0, 40.0, "Open Play"),
    "Wide Angle": (114.0, 22.0, "Open Play"),
    "Long Range": (90.0, 40.0, "Open Play"),
}

selected_preset = st.pills(
    "Quick Scenarios",
    options=list(PRESETS.keys()),
    default="Custom",
    selection_mode="single",
)
if selected_preset is None:
    selected_preset = "Custom"

default_x, default_y, default_type = PRESETS[selected_preset]

st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

col_left, col_right = st.columns([1.0, 1.15], gap="large")

with col_left:
    st.markdown('<div class="section-label">Coordinates & Match Context</div>', unsafe_allow_html=True)

    s1, s2 = st.columns(2)
    with s1:
        shot_x = st.slider("X Coordinate (60 to 120)", min_value=60.0, max_value=120.0, value=default_x, step=0.5)
    with s2:
        shot_y = st.slider("Y Coordinate (0 to 80)", min_value=0.0, max_value=80.0, value=default_y, step=0.5)

    c1, c2 = st.columns(2)
    with c1:
        body_part = st.selectbox("Body Part", ["Right Foot", "Left Foot", "Head", "Other"])
        shot_types = ["Open Play", "Free Kick", "Penalty", "Corner", "Kick Off"]
        shot_type = st.selectbox("Shot Type", shot_types, index=shot_types.index(default_type))
    with c2:
        shot_technique = st.selectbox(
            "Technique",
            ["Normal", "Half Volley", "Volley", "Lob", "Overhead Kick", "Backheel", "Diving Header"],
        )
        play_pattern = st.selectbox(
            "Play Pattern",
            [
                "Regular Play", "From Counter", "From Free Kick", "From Corner",
                "From Throw In", "From Goal Kick", "From Keeper", "From Kick Off", "Other",
            ],
        )

    under_pressure = st.toggle("Under Defensive Pressure", value=False)
    pressure_val = 1 if under_pressure else 0

    input_df, calc_dist, calc_ang = format_shot_input(
        x=shot_x,
        y=shot_y,
        shot_body_part_name=body_part,
        shot_technique_name=shot_technique,
        shot_type_name=shot_type,
        play_pattern_name=play_pattern,
        under_pressure=pressure_val,
    )

    pred_prob = predict_shot_probability(best_model, input_df)
    pred_pct = pred_prob * 100.0
    quality = interpret_shot_quality(pred_prob, calc_dist, calc_ang, body_part, pressure_val, shot_type)

    # Map tier color to our editorial Carbon & Acid Lime palette
    if pred_pct >= 30.0:
        tier_color = ACCENT_LIME
    elif pred_pct >= 15.0:
        tier_color = ACCENT_ICE
    elif pred_pct >= 7.0:
        tier_color = ACCENT_AMBER
    else:
        tier_color = ACCENT_CORAL

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # Predicted xG Hero Card
    factors_html = "".join(
        f"<li style='margin-bottom: 4px;'>{f}</li>" for f in quality["factors"]
    )
    factors_block = (
        f"<ul style='margin: 14px 0 0 0; padding-left: 18px; color: {TEXT_SECONDARY}; font-size: 0.83rem; line-height: 1.45;'>{factors_html}</ul>"
        if factors_html else ""
    )

    st.markdown(f"""
    <div style="background-color: {BG_SURFACE}; border: 1px solid {BORDER_SUBTLE}; border-radius: 10px; padding: 22px 24px;">
        <div style="display: flex; justify-content: space-between; align-items: center;">
            <span class="mono" style="color: {TEXT_MUTED}; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.1em;">
                Predicted xG
            </span>
            <span class="mono" style="color: {TEXT_SECONDARY}; font-size: 0.78rem; background-color: #1B1E24; padding: 3px 9px; border-radius: 4px; border: 1px solid {BORDER_SUBTLE};">
                {calc_dist:.1f} yd | {calc_ang:.1f}&deg;
            </span>
        </div>
        <div style="display: flex; align-items: baseline; gap: 14px; margin: 10px 0 8px 0;">
            <span style="font-family: 'Space Grotesk', sans-serif; font-size: 3.25rem; font-weight: 700; color: {tier_color}; line-height: 1; letter-spacing: -0.04em;">
                {pred_pct:.1f}%
            </span>
            <span style="font-size: 1rem; font-weight: 600; color: {TEXT_PRIMARY};">
                {quality['tier']}
            </span>
        </div>
        <div style="color: {TEXT_SECONDARY}; font-size: 0.86rem; line-height: 1.45;">
            {quality['summary']}
        </div>
        {factors_block}
    </div>
    """, unsafe_allow_html=True)

    st.progress(min(1.0, max(0.0, pred_prob)))

with col_right:
    st.markdown('<div class="section-label">Pitch Geometry & Shot Vector</div>', unsafe_allow_html=True)

    pitch = VerticalPitch(
        pitch_type="statsbomb",
        half=True,
        pitch_color=BG_SURFACE,
        line_color="#2E323D",
        linewidth=1.5,
        goal_type="box",
    )
    fig, ax = pitch.draw(figsize=(7.5, 6.0))
    fig.patch.set_facecolor(BG_SURFACE)

    pitch.lines(
        shot_x, shot_y, GOAL_CENTER_X, GOAL_CENTER_Y,
        ax=ax, color=ACCENT_LIME, linestyle="--", linewidth=1.8, alpha=0.9, label="Goal Trajectory"
    )
    pitch.lines(
        shot_x, shot_y, GOAL_CENTER_X, POST_BOTTOM_Y,
        ax=ax, color=ACCENT_ICE, linestyle=":", linewidth=1.4, alpha=0.65, label="Goalmouth Cone"
    )
    pitch.lines(
        shot_x, shot_y, GOAL_CENTER_X, POST_TOP_Y,
        ax=ax, color=ACCENT_ICE, linestyle=":", linewidth=1.4, alpha=0.65
    )
    pitch.scatter(
        shot_x, shot_y,
        ax=ax, s=210, color=tier_color, edgecolors="#0C0D0F", linewidth=2.0, zorder=5
    )

    ax.annotate(
        f"{calc_dist:.1f} yd | {calc_ang:.1f}°",
        xy=(shot_y, shot_x),
        xytext=(0, -22),
        textcoords="offset points",
        ha="center",
        va="top",
        color=TEXT_PRIMARY,
        fontsize=9.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#1B1E24", ec=tier_color, lw=1.0),
    )

    ax.legend(
        loc="upper left", facecolor="#1B1E24", edgecolor="#2E323D",
        labelcolor=TEXT_PRIMARY, fontsize=9, frameon=True
    )
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    st.markdown('<div class="section-label" style="margin-top: 12px;">Model Consensus</div>', unsafe_allow_html=True)
    model_items = list(all_models.items())
    for row_start in range(0, len(model_items), 2):
        cmp_cols = st.columns(2)
        for j, (m_name, pipe) in enumerate(model_items[row_start:row_start + 2]):
            p_val = predict_shot_probability(pipe, input_df) * 100.0
            is_champion = (m_name == "Gradient Boosting")
            val_color = ACCENT_LIME if is_champion else TEXT_PRIMARY
            tag = "Champion" if is_champion else "Baseline"
            with cmp_cols[j]:
                st.markdown(f"""
                <div style="background-color: {BG_SURFACE}; border: 1px solid {BORDER_SUBTLE}; border-radius: 8px; padding: 10px 14px; display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                    <div>
                        <div class="mono" style="color: {TEXT_SECONDARY}; font-size: 0.72rem; font-weight: 600; text-transform: uppercase;">
                            {m_name}
                        </div>
                        <div style="color: {ACCENT_LIME if is_champion else TEXT_MUTED}; font-size: 0.7rem;">
                            {tag}
                        </div>
                    </div>
                    <div style="font-family: 'Space Grotesk', sans-serif; font-size: 1.4rem; font-weight: 700; color: {val_color}; white-space: nowrap;">
                        {p_val:.1f}%
                    </div>
                </div>
                """, unsafe_allow_html=True)
