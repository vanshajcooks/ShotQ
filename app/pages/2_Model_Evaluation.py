"""
app/pages/2_Model_Evaluation.py - ShotIQ Model Evaluation & Explainability
"""

import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_utils import (
    apply_custom_css,
    render_sidebar,
    render_page_header,
    render_kpi,
    style_plotly_fig,
    load_metrics,
    PLOTS_DIR,
    BORDER_HEX,
    TEXT_SECONDARY,
    ACCENT_LIME,
    ACCENT_CORAL,
    ACCENT_ICE,
)

if not st.session_state.get("_shotiq_shell"):
    st.set_page_config(
        page_title="ShotIQ | Model Evaluation",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_custom_css()
    render_sidebar()

render_page_header(
    "03 / MODEL BENCHMARK",
    "Model Evaluation & Explainability",
    "Comparative evaluation across four classifiers on match-group-aware partitions.",
)

metrics, explainability = load_metrics()
val_metrics = metrics["validation_metrics"]
test_metrics = metrics["test_metrics_best_model"]
champion_name = metrics["best_model_name"]

# Champion KPI Strip
kpi_cols = st.columns(4)
render_kpi(kpi_cols[0], "Selected Model", champion_name, "Held-out test evaluation", ACCENT_LIME)
render_kpi(kpi_cols[1], "Test ROC-AUC", f"{test_metrics['roc_auc']:.4f}", "Discrimination")
render_kpi(kpi_cols[2], "Test PR-AUC", f"{test_metrics['pr_auc']:.4f}", "Precision-recall")
render_kpi(kpi_cols[3], "Test Brier Score", f"{test_metrics['brier_score']:.4f}", "Probability calibration")

st.markdown("<div style='height: 22px;'></div>", unsafe_allow_html=True)

# Validation Benchmark Table
st.markdown('<div class="section-label">Validation Partition Benchmark (13,205 Unseen-Match Shots)</div>', unsafe_allow_html=True)

comp_rows = []
for name, m in val_metrics.items():
    comp_rows.append({
        "Model": name,
        "ROC-AUC": round(m["roc_auc"], 4),
        "PR-AUC": round(m["pr_auc"], 4),
        "Brier Score": round(m["brier_score"], 4),
        "Log Loss": round(m["log_loss"], 4),
        "Accuracy": f"{m['accuracy']:.2%}",
        "F1 Score": round(m["f1_score"], 4),
        "Train Time (s)": round(m["training_time_seconds"], 2),
    })
comp_df = pd.DataFrame(comp_rows)
st.dataframe(comp_df, hide_index=True, use_container_width=True)

st.markdown("<div style='height: 22px;'></div>", unsafe_allow_html=True)

# Diagnostic Curves
st.markdown('<div class="section-label">Diagnostic Curves</div>', unsafe_allow_html=True)
tab1, tab2, tab3, tab4 = st.tabs([
    "ROC Curves",
    "Precision-Recall",
    "Probability Calibration",
    "Confusion Matrix",
])

with tab1:
    roc_img = PLOTS_DIR / "roc_curves_comparison.png"
    if roc_img.exists():
        st.image(str(roc_img), use_container_width=True)

with tab2:
    pr_img = PLOTS_DIR / "pr_curves_comparison.png"
    if pr_img.exists():
        st.image(str(pr_img), use_container_width=True)

with tab3:
    cal_img = PLOTS_DIR / "calibration_curves_comparison.png"
    if cal_img.exists():
        st.image(str(cal_img), use_container_width=True)

with tab4:
    cm_img = PLOTS_DIR / "confusion_matrix_best_model.png"
    if cm_img.exists():
        st.image(str(cm_img), width=620)

st.markdown("<div style='height: 22px;'></div>", unsafe_allow_html=True)

# Explainability
st.markdown('<div class="section-label">Feature Explainability</div>', unsafe_allow_html=True)
exp_tab1, exp_tab2, exp_tab3 = st.tabs([
    "Permutation Importance",
    "Tree Feature Importance",
    "Logistic Regression Weights",
])

with exp_tab1:
    perm_data = pd.DataFrame(explainability["permutation_importance"]).sort_values("importance_mean", ascending=True)
    fig_perm = go.Figure(go.Bar(
        x=perm_data["importance_mean"],
        y=perm_data["feature"],
        orientation="h",
        error_x=dict(type="data", array=perm_data["importance_std"], visible=True, color=TEXT_SECONDARY),
        text=perm_data["importance_mean"].apply(lambda v: f"{v:.4f}"),
        textposition="outside",
        textfont=dict(color=TEXT_SECONDARY, size=11),
        marker_color=ACCENT_LIME,
        hovertemplate="%{y}: %{x:.4f} ROC-AUC drop<extra></extra>",
    ))
    style_plotly_fig(fig_perm, height=350, margin=dict(t=20, b=36, l=20, r=52))
    fig_perm.update_layout(
        xaxis=dict(title="Validation ROC-AUC Drop When Shuffled", showgrid=True, gridcolor=BORDER_HEX),
        yaxis=dict(title=None, showgrid=False),
    )
    st.plotly_chart(fig_perm, use_container_width=True)

with exp_tab2:
    tree_data = pd.DataFrame(explainability["tree_feature_importances"]).head(10).sort_values("importance", ascending=True)
    fig_tree = go.Figure(go.Bar(
        x=tree_data["importance"] * 100,
        y=tree_data["feature"],
        orientation="h",
        text=(tree_data["importance"] * 100).apply(lambda v: f"{v:.1f}%"),
        textposition="outside",
        textfont=dict(color=TEXT_SECONDARY, size=11),
        marker_color=ACCENT_ICE,
        hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
    ))
    style_plotly_fig(fig_tree, height=360, margin=dict(t=20, b=36, l=20, r=52))
    fig_tree.update_layout(
        xaxis=dict(title="Impurity Reduction (% MDI)", showgrid=True, gridcolor=BORDER_HEX),
        yaxis=dict(title=None, showgrid=False),
    )
    st.plotly_chart(fig_tree, use_container_width=True)

with exp_tab3:
    lr_data = pd.DataFrame(explainability["logistic_regression_coefficients"]).head(12).sort_values("coefficient", ascending=True)
    lr_colors = [ACCENT_LIME if c > 0 else ACCENT_CORAL for c in lr_data["coefficient"]]
    fig_lr = go.Figure(go.Bar(
        x=lr_data["coefficient"],
        y=lr_data["feature"],
        orientation="h",
        text=lr_data["coefficient"].apply(lambda v: f"{v:+.2f}"),
        textposition="outside",
        textfont=dict(color=TEXT_SECONDARY, size=11),
        marker_color=lr_colors,
        hovertemplate="%{y}: %{x:+.3f} log-odds<extra></extra>",
    ))
    style_plotly_fig(fig_lr, height=380, margin=dict(t=20, b=36, l=20, r=52))
    fig_lr.update_layout(
        xaxis=dict(title="Log-Odds Coefficient", showgrid=True, gridcolor=BORDER_HEX, zeroline=True, zerolinecolor="#3A3F4B"),
        yaxis=dict(title=None, showgrid=False),
    )
    st.plotly_chart(fig_lr, use_container_width=True)
