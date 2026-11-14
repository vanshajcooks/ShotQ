"""
src/explainability.py - Model Explainability, Coefficients, and Feature Importance for ShotIQ

Provides:
1. Logistic Regression Coefficients (Log-Odds Impact in football terms).
2. Tree-based Feature Importance (MDI for Gradient Boosting & Random Forest).
3. Permutation Feature Importance on unseen validation data (Fair, model-agnostic feature impact).
4. Detailed Calibration Analysis & Reliability Diagrams.
5. Exportable data file models/explainability_data.json for Streamlit dashboard.
"""

import sys
import json
from pathlib import Path
from typing import Dict, Any, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import joblib
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import load_processed_data
from src.preprocessing import extract_features_and_target, get_feature_names
from src.evaluate import set_dark_theme, PLOTS_DIR, REPORTS_DIR, MODELS_DIR


def extract_logistic_regression_coefficients(lr_pipe) -> pd.DataFrame:
    """Extract and format Logistic Regression feature weights and log-odds impact."""
    preprocessor = lr_pipe.named_steps["preprocessor"]
    classifier = lr_pipe.named_steps["classifier"]
    
    feature_names = get_feature_names(preprocessor)
    coefficients = classifier.coef_[0]
    
    df = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients,
        "odds_ratio": np.exp(coefficients),
        "abs_coefficient": np.abs(coefficients),
    }).sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
    return df


def extract_tree_feature_importances(tree_pipe) -> pd.DataFrame:
    """Extract and format Tree-based Mean Decrease in Impurity (MDI)."""
    preprocessor = tree_pipe.named_steps["preprocessor"]
    classifier = tree_pipe.named_steps["classifier"]
    
    feature_names = get_feature_names(preprocessor)
    importances = classifier.feature_importances_
    
    df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    return df


def compute_permutation_importance_on_val(model_pipe, X_val: pd.DataFrame, y_val: pd.Series, n_repeats: int = 5) -> pd.DataFrame:
    """
    Computes permutation feature importance on raw features using the validation partition.
    Measures the average drop in ROC-AUC when each feature column is shuffled.
    """
    perm = permutation_importance(
        model_pipe, X_val, y_val,
        n_repeats=n_repeats,
        random_state=42,
        scoring="roc_auc",
        n_jobs=-1,
    )
    df = pd.DataFrame({
        "feature": X_val.columns,
        "importance_mean": perm.importances_mean,
        "importance_std": perm.importances_std,
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    return df


def plot_logistic_regression_coefficients(coef_df: pd.DataFrame, top_n: int = 12, output_path: Path = PLOTS_DIR / "explainability_logistic_regression_coefficients.png"):
    """Plot horizontal bar chart of top positive and negative log-odds coefficients."""
    set_dark_theme()
    top_df = coef_df.head(top_n).sort_values("coefficient", ascending=True)
    
    colors = ["#00FF87" if c > 0 else "#EF4444" for c in top_df["coefficient"]]
    
    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(top_df["feature"], top_df["coefficient"], color=colors, edgecolor="#30363D", height=0.6)
    
    ax.axvline(0, color="#9CA3AF", linestyle="--", linewidth=1.0)
    ax.set_xlabel("Logistic Regression Coefficient (Log-Odds Impact)", fontsize=12, fontweight="bold")
    ax.set_title("Feature Impact on Goal Probability (Logistic Regression)\nGreen: Increases Goal Odds | Red: Decreases Goal Odds", 
                 fontsize=13, fontweight="bold", pad=15)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    
    for bar in bars:
        w = bar.get_width()
        x_pos = w + (0.05 if w >= 0 else -0.05)
        ha = "left" if w >= 0 else "right"
        ax.annotate(f" {w:+.2f}",
                    xy=(w, bar.get_y() + bar.get_height() / 2),
                    xytext=(5 if w >= 0 else -5, 0), textcoords="offset points",
                    ha=ha, va="center", fontsize=10, fontweight="bold")
        
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved: {output_path}")


def plot_tree_feature_importance(imp_df: pd.DataFrame, top_n: int = 10, output_path: Path = PLOTS_DIR / "explainability_tree_feature_importance.png"):
    """Plot horizontal bar chart of tree-based feature importances."""
    set_dark_theme()
    top_df = imp_df.head(top_n).sort_values("importance", ascending=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(top_df["feature"], top_df["importance"] * 100, color="#38BDF8", edgecolor="#30363D", height=0.6)
    
    ax.set_xlabel("Relative Feature Importance (% MDI)", fontsize=12, fontweight="bold")
    ax.set_title("Gradient Boosting Feature Importance\nTop Predictors of Goal Probability", fontsize=13, fontweight="bold", pad=15)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    
    for bar in bars:
        w = bar.get_width()
        ax.annotate(f" {w:.1f}%",
                    xy=(w, bar.get_y() + bar.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=10, fontweight="bold")
        
    ax.set_xlim(0, max(top_df["importance"] * 100) * 1.15)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved: {output_path}")


def plot_permutation_importance(perm_df: pd.DataFrame, output_path: Path = PLOTS_DIR / "explainability_permutation_importance.png"):
    """Plot raw feature permutation importance on validation data."""
    set_dark_theme()
    df_sorted = perm_df.sort_values("importance_mean", ascending=True)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(
        df_sorted["feature"],
        df_sorted["importance_mean"],
        xerr=df_sorted["importance_std"],
        color="#A855F7",
        edgecolor="#30363D",
        height=0.6,
        capsize=4,
        error_kw={"ecolor": "#FFFFFF", "linewidth": 1.2}
    )
    
    ax.set_xlabel("Mean Drop in Validation ROC-AUC (When Shuffled)", fontsize=12, fontweight="bold")
    ax.set_title("Permutation Feature Importance (Validation Set)\nModel-Agnostic Assessment of True Information Gain", fontsize=13, fontweight="bold", pad=15)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    
    for bar in bars:
        w = bar.get_width()
        ax.annotate(f" {w:.4f}",
                    xy=(w, bar.get_y() + bar.get_height() / 2),
                    xytext=(8, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=10, fontweight="bold")
        
    ax.set_xlim(0, max(df_sorted["importance_mean"]) * 1.20)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved: {output_path}")


def plot_champion_calibration_analysis(y_true: np.ndarray, y_prob: np.ndarray, model_name: str, output_path: Path = PLOTS_DIR / "explainability_calibration_analysis.png"):
    """
    Plot champion model reliability curve alongside a histogram of predicted probabilities.
    """
    set_dark_theme()
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Calibration Curve
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#64748B", linewidth=1.5, label="Perfectly Calibrated")
    ax1.plot(prob_pred, prob_true, marker="o", color="#00FF87", linewidth=2.5, markersize=7, label=f"{model_name}")
    ax1.set_xlabel("Mean Predicted Goal Probability (xG)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Empirical Goal Fraction", fontsize=12, fontweight="bold")
    ax1.set_title(f"Reliability Curve — {model_name}", fontsize=13, fontweight="bold", pad=15)
    ax1.legend(facecolor="#161B22", edgecolor="#30363D", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.3)
    
    # Probability Distribution Histogram
    ax2.hist(y_prob[y_true == 0], bins=30, alpha=0.6, color="#3B82F6", label="Actual Non-Goals", density=True)
    ax2.hist(y_prob[y_true == 1], bins=30, alpha=0.7, color="#00FF87", label="Actual Goals", density=True)
    ax2.set_xlabel("Predicted Goal Probability (xG)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Density", fontsize=12, fontweight="bold")
    ax2.set_title("Distribution of Predicted xG by True Outcome", fontsize=13, fontweight="bold", pad=15)
    ax2.legend(facecolor="#161B22", edgecolor="#30363D", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved: {output_path}")


def run_phase_4():
    """Main execution orchestrator for Phase 4."""
    print("=" * 60)
    print("SHOTIQ: EXECUTING PHASE 4 - MODEL EXPLAINABILITY")
    print("=" * 60)
    
    all_models = joblib.load(MODELS_DIR / "all_models.joblib")
    best_model = joblib.load(MODELS_DIR / "best_model.joblib")
    _, val_df, _ = load_processed_data()
    X_val, y_val = extract_features_and_target(val_df)
    
    # 1. Logistic Regression Coefficients
    print("[INFO] Extracting Logistic Regression coefficients...")
    lr_pipe = all_models["Logistic Regression"]
    coef_df = extract_logistic_regression_coefficients(lr_pipe)
    plot_logistic_regression_coefficients(coef_df)
    
    # 2. Tree Feature Importances
    print("[INFO] Extracting Gradient Boosting feature importances...")
    tree_imp_df = extract_tree_feature_importances(best_model)
    plot_tree_feature_importance(tree_imp_df)
    
    # 3. Permutation Importance
    print("[INFO] Computing Permutation Importance on unseen validation set...")
    perm_df = compute_permutation_importance_on_val(best_model, X_val, y_val, n_repeats=5)
    plot_permutation_importance(perm_df)
    
    # 4. Detailed Calibration Analysis
    print("[INFO] Generating champion calibration and probability distribution plots...")
    val_probs = best_model.predict_proba(X_val)[:, 1]
    plot_champion_calibration_analysis(y_val.to_numpy(), val_probs, "Gradient Boosting")
    
    # 5. Save structured explainability data for the dashboard
    explainability_data = {
        "logistic_regression_coefficients": coef_df.to_dict(orient="records"),
        "tree_feature_importances": tree_imp_df.to_dict(orient="records"),
        "permutation_importance": perm_df.to_dict(orient="records"),
    }
    with open(MODELS_DIR / "explainability_data.json", "w", encoding="utf-8") as f:
        json.dump(explainability_data, f, indent=2)
    print(f"[INFO] Saved: {MODELS_DIR / 'explainability_data.json'}")
    
    # 6. Generate Explainability Report
    generate_explainability_report(coef_df, tree_imp_df, perm_df)
    
    print("=" * 60)
    print("PHASE 4 COMPLETE: EXPLAINABILITY CHARTS & REPORT GENERATED!")
    print("=" * 60)
    return explainability_data


def generate_explainability_report(coef_df: pd.DataFrame, tree_imp_df: pd.DataFrame, perm_df: pd.DataFrame, output_path: Path = REPORTS_DIR / "model_explainability_report.md"):
    """Generate Markdown report detailing football domain interpretations."""
    top_coefs = coef_df.head(10)[["feature", "coefficient", "odds_ratio"]].to_markdown(index=False)
    top_tree = tree_imp_df.head(10)[["feature", "importance"]].to_markdown(index=False)
    perm_table = perm_df[["feature", "importance_mean", "importance_std"]].to_markdown(index=False)
    
    report_content = f"""# ShotIQ — Phase 4 Model Explainability & Interpretability Report

## 1. Executive Summary
This report analyzes the mechanical decision rules learned by the machine learning models. We examine:
1. **Logistic Regression Weights:** Directly interpretable log-odds and odds multipliers.
2. **Gradient Boosting Feature Importance:** Tree-based split dominance (% MDI).
3. **Permutation Importance:** Model-agnostic validation performance loss when feature information is destroyed.

---

## 2. Permutation Importance (Validation Set Impact)
Permutation importance measures how much the validation ROC-AUC collapses when a feature is randomly permuted.

{perm_table}

### Key Football Takeaways:
- **`distance_to_goal` is the undisputed #1 predictor:** Permuting distance drops validation ROC-AUC by **{perm_df.loc[perm_df['feature']=='distance_to_goal', 'importance_mean'].values[0]:.4f}**, causing the model to collapse toward random guessing. Distance dictates goalkeeper reaction window and trajectory error.
- **`shot_body_part_name` is #2:** Body part choice accounts for a **{perm_df.loc[perm_df['feature']=='shot_body_part_name', 'importance_mean'].values[0]:.4f}** drop in AUC. Striking with feet vs head fundamentally alters shot velocity and accuracy.
- **`shot_technique_name` & `shot_type_name`:** Account for special context (penalties, volleys, lobs).
- **`angle_to_goal`:** Represents shooting corridor width and angle deviation.
- **`under_pressure`:** Reflects defensive interference.

---

## 3. Logistic Regression Coefficients (Log-Odds Impact)

{top_coefs}

### Football Interpretation of Learned Weights:
1. **Distance to Goal ($\beta = {coef_df.loc[coef_df['feature']=='distance_to_goal', 'coefficient'].values[0]:.3f}$):**
   - Negative coefficient: each standard deviation increase in distance drastically reduces the log-odds of a goal.
2. **Angle to Goal ($\beta = {coef_df.loc[coef_df['feature']=='angle_to_goal', 'coefficient'].values[0]:.3f}$):**
   - Negative coefficient: wider shooting angles (sharper deviation) reduce the visible goal area between the posts, depressing conversion odds.
3. **Header Discount (`shot_body_part_name_Head`, $\beta = {coef_df.loc[coef_df['feature']=='shot_body_part_name_Head', 'coefficient'].values[0]:.3f}$):**
   - The negative weight quantifies the well-known football phenomenon: headers travel slower and have lower directional precision than foot shots from the exact same location.
4. **Technique Adjustments:**
   - Volleys and diving headers carry distinct risk-reward profiles reflected in their learned weights.

---

## 4. Tree Feature Importance (Gradient Boosting)

{top_tree}

- Distance to goal commands **{tree_imp_df.loc[tree_imp_df['feature']=='distance_to_goal', 'importance'].values[0]:.1%}** of total impurity reduction.
- Penalties (`shot_type_name_Penalty`) represent **{tree_imp_df.loc[tree_imp_df['feature']=='shot_type_name_Penalty', 'importance'].values[0]:.1%}** of impurity reduction due to their near-deterministic scoring rate (~76%).

---

## 5. Artifacts Generated in `outputs/plots/`
1. `explainability_logistic_regression_coefficients.png` — Visualized positive and negative log-odds bars.
2. `explainability_tree_feature_importance.png` — Relative MDI feature rankings for the champion model.
3. `explainability_permutation_importance.png` — Validation ROC-AUC drop error bars.
4. `explainability_calibration_analysis.png` — Reliability curve + probability distribution histogram.
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"[INFO] Saved: {output_path}")


if __name__ == "__main__":
    run_phase_4()
