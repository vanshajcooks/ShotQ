"""
app/pages/2_Model_Evaluation.py - ShotIQ Page 3: Machine Learning Model Evaluation & Explainability

Features:
- Comparison table across all 4 models on zero-leakage validation split.
- ROC Curves, PR Curves, and Probability Calibration Diagrams.
- Held-out test set performance of the champion Gradient Boosting model.
- Confusion matrix heatmap.
- Feature importance, permutation importance, and Logistic Regression coefficients.
"""

import sys
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_utils import apply_custom_css, render_sidebar, load_metrics, PLOTS_DIR


st.set_page_config(
    page_title="ShotIQ — Model Evaluation & Explainability",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_custom_css()
render_sidebar()

st.markdown("""
<div style="margin-bottom: 25px;">
    <h1 style="font-size: 2.3rem; font-weight: 800; margin-bottom: 6px;">
        🧠 Model Evaluation & <span style="color: #00FF87;">Explainability</span>
    </h1>
    <p style="color: #9CA3AF; font-size: 1.05rem;">
        Rigorous comparison of four binary classification algorithms evaluated on match-group-aware partitions.
    </p>
</div>
""", unsafe_allow_html=True)

metrics, explainability = load_metrics()
val_metrics = metrics["validation_metrics"]
test_metrics = metrics["test_metrics_best_model"]
champion_name = metrics["best_model_name"]

# -------------------------------------------------------------
# Champion KPI Banner
# -------------------------------------------------------------
st.markdown(f"""
<div style="background: linear-gradient(135deg, rgba(0, 255, 135, 0.1) 0%, rgba(56, 189, 248, 0.05) 100%); 
            border: 1px solid rgba(0, 255, 135, 0.3); border-radius: 10px; padding: 18px 24px; margin-bottom: 25px;">
    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;">
        <div>
            <span class="badge badge-green">Champion Model</span>
            <h2 style="margin: 6px 0 2px 0; font-size: 1.8rem; font-weight: 800; color: #FFFFFF;">
                {champion_name} Classifier
            </h2>
            <div style="color: #9CA3AF; font-size: 0.9rem;">
                Selected for optimal trade-off between discrimination (ROC-AUC) and true probability calibration (Brier Score).
            </div>
        </div>
        <div style="display: flex; gap: 20px; margin-top: 10px;">
            <div style="text-align: right;">
                <div style="font-size: 0.8rem; color: #9CA3AF; text-transform: uppercase;">Test ROC-AUC</div>
                <div style="font-size: 1.6rem; font-weight: 800; color: #00FF87;">{test_metrics['roc_auc']:.4f}</div>
            </div>
            <div style="text-align: right;">
                <div style="font-size: 0.8rem; color: #9CA3AF; text-transform: uppercase;">Test PR-AUC</div>
                <div style="font-size: 1.6rem; font-weight: 800; color: #38BDF8;">{test_metrics['pr_auc']:.4f}</div>
            </div>
            <div style="text-align: right;">
                <div style="font-size: 0.8rem; color: #9CA3AF; text-transform: uppercase;">Brier Score</div>
                <div style="font-size: 1.6rem; font-weight: 800; color: #F59E0B;">{test_metrics['brier_score']:.4f}</div>
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# Section 1: Validation Comparison Table
# -------------------------------------------------------------
st.markdown("### 📊 Validation Partition Benchmark (Zero Match-Leakage)")
st.caption("Evaluated on 13,205 validation shots originating strictly from matches unseen during model training.")

comp_rows = []
for name, m in val_metrics.items():
    comp_rows.append({
        "Model": name,
        "ROC-AUC": f"{m['roc_auc']:.4f}",
        "PR-AUC": f"{m['pr_auc']:.4f}",
        "Brier Score (↓)": f"{m['brier_score']:.4f}",
        "Log Loss (↓)": f"{m['log_loss']:.4f}",
        "Accuracy": f"{m['accuracy']:.2%}",
        "F1 Score": f"{m['f1_score']:.4f}",
        "Train Time": f"{m['training_time_seconds']:.2f}s",
    })
comp_df = pd.DataFrame(comp_rows)
st.dataframe(comp_df, hide_index=True, use_container_width=True)

# -------------------------------------------------------------
# Section 2: Evaluation Curves & Metrics Bar Chart
# -------------------------------------------------------------
st.markdown("---")
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 ROC Curves",
    "🎯 Precision-Recall Curves",
    "⚖️ Probability Calibration",
    "🧩 Test Confusion Matrix"
])

with tab1:
    st.markdown("#### Receiver Operating Characteristic (ROC)")
    st.caption("Demonstrates the True Positive Rate vs False Positive Rate trade-off across all probability thresholds.")
    roc_img = PLOTS_DIR / "roc_curves_comparison.png"
    if roc_img.exists():
        st.image(str(roc_img), use_container_width=True)

with tab2:
    st.markdown("#### Precision-Recall Curves (PR-AUC)")
    st.caption("Essential for evaluating imbalanced target distributions (~11.1% goal base rate).")
    pr_img = PLOTS_DIR / "pr_curves_comparison.png"
    if pr_img.exists():
        st.image(str(pr_img), use_container_width=True)

with tab3:
    st.markdown("#### Probability Calibration (Reliability Diagram)")
    st.caption("Assesses whether predicted xG matches empirical reality (e.g. shots with 0.20 xG should score 20% of the time).")
    cal_img = PLOTS_DIR / "calibration_curves_comparison.png"
    if cal_img.exists():
        st.image(str(cal_img), use_container_width=True)

with tab4:
    st.markdown(f"#### Test Set Confusion Matrix ({champion_name})")
    st.caption("Evaluated on 13,097 held-out test shots at the standard 0.50 classification threshold.")
    cm_img = PLOTS_DIR / "confusion_matrix_best_model.png"
    if cm_img.exists():
        st.image(str(cm_img), width=650)

# -------------------------------------------------------------
# Section 3: Explainability & Interpretability
# -------------------------------------------------------------
st.markdown("---")
st.markdown("### 🔬 Model Explainability & Feature Impact")

exp_tab1, exp_tab2, exp_tab3 = st.tabs([
    "🌲 Tree Feature Importance",
    "🎲 Permutation Importance",
    "📐 Logistic Regression Weights"
])

with exp_tab1:
    st.markdown("#### Gradient Boosting Impurity Reduction (% MDI)")
    st.caption("Proportion of total split impurity reduction attributed to each one-hot encoded feature.")
    tree_data = pd.DataFrame(explainability["tree_feature_importances"]).head(10)
    
    fig_tree = px.bar(
        tree_data.sort_values("importance", ascending=True),
        x="importance",
        y="feature",
        orientation="h",
        text=tree_data.sort_values("importance", ascending=True)["importance"].apply(lambda v: f"{v*100:.1f}%"),
        color="importance",
        color_continuous_scale="Blues",
    )
    fig_tree.update_layout(
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        font=dict(color="#FFFFFF"),
        height=380,
        coloraxis_showscale=False,
        xaxis=dict(title="Relative Importance (% MDI)", showgrid=True, gridcolor="#21262D"),
        yaxis=dict(title=""),
    )
    st.plotly_chart(fig_tree, use_container_width=True)
    st.info("💡 **Domain Insight:** Distance to goal center dominates over **53%** of all tree decisions, followed by penalty kick status (11.3%) and heading context (8.8%).")

with exp_tab2:
    st.markdown("#### Permutation Importance on Validation Partition")
    st.caption("Model-agnostic evaluation showing the average drop in validation ROC-AUC when each raw feature column is shuffled.")
    perm_data = pd.DataFrame(explainability["permutation_importance"]).sort_values("importance_mean", ascending=True)
    
    fig_perm = px.bar(
        perm_data,
        x="importance_mean",
        y="feature",
        orientation="h",
        error_x="importance_std",
        text=perm_data["importance_mean"].apply(lambda v: f"{v:.4f}"),
        color_discrete_sequence=["#A855F7"],
    )
    fig_perm.update_layout(
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        font=dict(color="#FFFFFF"),
        height=360,
        xaxis=dict(title="Validation ROC-AUC Drop When Shuffled", showgrid=True, gridcolor="#21262D"),
        yaxis=dict(title=""),
    )
    st.plotly_chart(fig_perm, use_container_width=True)
    st.warning("⚠️ **Key Takeaway:** Shuffling `distance_to_goal` causes a devastating **0.2787** collapse in ROC-AUC, proving it is the single most critical feature.")

with exp_tab3:
    st.markdown("#### Logistic Regression Feature Coefficients (Log-Odds Impact)")
    st.caption("Linear model weights directly quantify positive vs negative odds contribution.")
    lr_data = pd.DataFrame(explainability["logistic_regression_coefficients"]).head(12)
    lr_data["color"] = lr_data["coefficient"].apply(lambda c: "#00FF87" if c > 0 else "#EF4444")
    
    fig_lr = px.bar(
        lr_data.sort_values("coefficient", ascending=True),
        x="coefficient",
        y="feature",
        orientation="h",
        text=lr_data.sort_values("coefficient", ascending=True)["coefficient"].apply(lambda v: f"{v:+.2f}"),
        color="color",
        color_discrete_map="identity",
    )
    fig_lr.update_layout(
        paper_bgcolor="#161B22",
        plot_bgcolor="#161B22",
        font=dict(color="#FFFFFF"),
        height=400,
        xaxis=dict(title="Log-Odds Weight (β)", showgrid=True, gridcolor="#21262D"),
        yaxis=dict(title=""),
    )
    st.plotly_chart(fig_lr, use_container_width=True)
    st.success("⚽ **Physical Intuition Verified:** Negative weights for `distance_to_goal` (-1.58), `angle_to_goal` (-0.71), and `shot_body_part_name_Head` (-0.90) mirror true football mechanics.")
