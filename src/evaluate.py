"""
src/evaluate.py - Evaluation Metrics, Curves, and Comparison Visualizations for ShotIQ

Computes:
- ROC-AUC, PR-AUC (Average Precision)
- Brier Score, Log Loss
- Precision, Recall, F1-Score, Accuracy
- Confusion Matrix

Generates dark sports-analytics visualizations:
- ROC Curves Comparison
- Precision-Recall Curves Comparison
- Probability Calibration Curves (Reliability Diagram)
- Model Comparison Bar Chart
- Confusion Matrix Heatmap
"""

import sys
from pathlib import Path
from typing import Dict, Any, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
from sklearn.calibration import calibration_curve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PLOTS_DIR = PROJECT_ROOT / "outputs" / "plots"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
MODELS_DIR = PROJECT_ROOT / "models"


def set_dark_theme():
    """Consistent dark sports analytics theme."""
    plt.style.use("dark_background")
    plt.rcParams.update({
        "figure.facecolor": "#0E1117",
        "axes.facecolor": "#161B22",
        "axes.edgecolor": "#30363D",
        "axes.labelcolor": "#E5E7EB",
        "xtick.color": "#9CA3AF",
        "ytick.color": "#9CA3AF",
        "grid.color": "#21262D",
        "text.color": "#FFFFFF",
        "font.family": "sans-serif",
    })


def compute_comprehensive_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
    """
    Computes all classification and probability calibration metrics.
    """
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
        },
    }


def plot_roc_curves(model_predictions: Dict[str, np.ndarray], y_true: np.ndarray, output_path: Path = PLOTS_DIR / "roc_curves_comparison.png"):
    """Plot overlaid ROC curves for all models."""
    set_dark_theme()
    fig, ax = plt.subplots(figsize=(9, 7))
    
    colors = ["#3B82F6", "#F59E0B", "#A855F7", "#00FF87"]
    
    for (name, y_prob), color in zip(model_predictions.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})", color=color, linewidth=2.2)
        
    ax.plot([0, 1], [0, 1], linestyle="--", color="#64748B", linewidth=1.5, label="Random Chance (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12, fontweight="bold")
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)", fontsize=12, fontweight="bold")
    ax.set_title("ROC Curves Comparison — Goal Prediction (xG)", fontsize=14, fontweight="bold", pad=15)
    ax.legend(loc="lower right", facecolor="#161B22", edgecolor="#30363D", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved: {output_path}")


def plot_pr_curves(model_predictions: Dict[str, np.ndarray], y_true: np.ndarray, output_path: Path = PLOTS_DIR / "pr_curves_comparison.png"):
    """Plot overlaid Precision-Recall curves for all models."""
    set_dark_theme()
    fig, ax = plt.subplots(figsize=(9, 7))
    
    colors = ["#3B82F6", "#F59E0B", "#A855F7", "#00FF87"]
    baseline = np.mean(y_true)
    
    for (name, y_prob), color in zip(model_predictions.items(), colors):
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        ap = average_precision_score(y_true, y_prob)
        ax.plot(recall, precision, label=f"{name} (PR-AUC = {ap:.4f})", color=color, linewidth=2.2)
        
    ax.axhline(baseline, color="#64748B", linestyle="--", linewidth=1.5, label=f"No-Skill Baseline ({baseline:.1%})")
    ax.set_xlabel("Recall (Goal Detection Rate)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Precision (Positive Predictive Value)", fontsize=12, fontweight="bold")
    ax.set_title("Precision-Recall Curves Comparison", fontsize=14, fontweight="bold", pad=15)
    ax.legend(loc="upper right", facecolor="#161B22", edgecolor="#30363D", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved: {output_path}")


def plot_calibration_curves(model_predictions: Dict[str, np.ndarray], y_true: np.ndarray, output_path: Path = PLOTS_DIR / "calibration_curves_comparison.png"):
    """
    Plot calibration curves (reliability diagram) to evaluate whether predicted probabilities
    accurately reflect empirical real-world goal rates.
    """
    set_dark_theme()
    fig, ax = plt.subplots(figsize=(9, 7))
    
    colors = ["#3B82F6", "#F59E0B", "#A855F7", "#00FF87"]
    
    ax.plot([0, 1], [0, 1], "w--", linewidth=1.5, alpha=0.7, label="Perfect Calibration")
    
    for (name, y_prob), color in zip(model_predictions.items(), colors):
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
        brier = brier_score_loss(y_true, y_prob)
        ax.plot(prob_pred, prob_true, marker="o", color=color, linewidth=2.0, label=f"{name} (Brier = {brier:.4f})")
        
    ax.set_xlabel("Mean Predicted Goal Probability", fontsize=12, fontweight="bold")
    ax.set_ylabel("Fraction of Actual Goals", fontsize=12, fontweight="bold")
    ax.set_title("Probability Calibration (Reliability Diagram)\nAssessing xG Output Truthfulness", fontsize=14, fontweight="bold", pad=15)
    ax.legend(loc="lower right", facecolor="#161B22", edgecolor="#30363D", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved: {output_path}")


def plot_model_comparison_bar(val_metrics: Dict[str, Dict[str, float]], output_path: Path = PLOTS_DIR / "model_comparison_metrics.png"):
    """Grouped bar chart comparing validation metrics across the four models."""
    set_dark_theme()
    
    model_names = list(val_metrics.keys())
    roc_aucs = [val_metrics[m]["roc_auc"] for m in model_names]
    pr_aucs = [val_metrics[m]["pr_auc"] for m in model_names]
    brier_scores = [val_metrics[m]["brier_score"] for m in model_names]
    
    x = np.arange(len(model_names))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(11, 6))
    
    rects1 = ax.bar(x - width, roc_aucs, width, label="ROC-AUC", color="#00FF87", edgecolor="#30363D")
    rects2 = ax.bar(x, pr_aucs, width, label="PR-AUC", color="#38BDF8", edgecolor="#30363D")
    rects3 = ax.bar(x + width, brier_scores, width, label="Brier Score (Lower is Better)", color="#F59E0B", edgecolor="#30363D")
    
    ax.set_ylabel("Score", fontsize=12, fontweight="bold")
    ax.set_title("ShotIQ Model Comparison on Validation Partition (Zero-Leakage)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=11, fontweight="bold")
    ax.legend(facecolor="#161B22", edgecolor="#30363D", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.3f}",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9, fontweight="bold")
            
    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)
    
    ax.set_ylim(0, 1.0)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved: {output_path}")


def plot_confusion_matrix(cm_dict: Dict[str, int], model_name: str, split_name: str, output_path: Path = PLOTS_DIR / "confusion_matrix_best_model.png"):
    """Heatmap visualization of the confusion matrix."""
    set_dark_theme()
    cm = np.array([
        [cm_dict["true_negatives"], cm_dict["false_positives"]],
        [cm_dict["false_negatives"], cm_dict["true_positives"]],
    ])
    
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt=",d", cmap="Blues", cbar=False,
        xticklabels=["Predicted Non-Goal", "Predicted Goal"],
        yticklabels=["Actual Non-Goal", "Actual Goal"],
        ax=ax, annot_kws={"size": 13, "weight": "bold"}
    )
    
    ax.set_title(f"Confusion Matrix — {model_name}\n({split_name} Set, Threshold = 0.50)", fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Saved: {output_path}")
