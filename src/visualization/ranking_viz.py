from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import auc

matplotlib.use("Agg")


def plot_feature_importance(
    feature_names: list[str],
    importances: np.ndarray,
    output_path: str | Path = "feature_importance.png",
    top_n: int = 20,
    fmt: str = "png",
) -> None:
    sorted_idx = np.argsort(importances)[::-1]
    top_idx = sorted_idx[:top_n]
    top_names = [feature_names[i] for i in top_idx][::-1]
    top_vals = importances[top_idx][::-1]

    fig, ax = plt.subplots(figsize=(10, max(4, len(top_names) * 0.35)))
    fig.patch.set_facecolor("white")

    colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(top_names)))
    ax.barh(range(len(top_names)), top_vals, color=colors, edgecolor="black", linewidth=0.5)

    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names, fontsize=9)
    ax.set_xlabel("Absolute Coefficient (Importance)", fontsize=11)
    ax.set_title(f"Top {len(top_names)} Feature Importances", fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    output = Path(output_path)
    fig.savefig(output, dpi=300, bbox_inches="tight", format=fmt)
    plt.close(fig)


def plot_roc_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    roc_auc: float,
    output_path: str | Path = "roc_curve.png",
    fmt: str = "png",
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor("white")

    ax.plot(
        fpr, tpr, color="#2E86AB", lw=2.5,
        label=f"ROC curve (AUC = {roc_auc:.3f})",
    )
    ax.plot([0, 1], [0, 1], color="#A0A0A0", lw=1.5, linestyle="--", label="Random classifier")

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("Receiver Operating Characteristic", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    output = Path(output_path)
    fig.savefig(output, dpi=300, bbox_inches="tight", format=fmt)
    plt.close(fig)


def plot_pr_curve(
    precision: np.ndarray,
    recall: np.ndarray,
    avg_precision: float,
    output_path: str | Path = "pr_curve.png",
    fmt: str = "png",
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.patch.set_facecolor("white")

    pr_auc = auc(recall, precision)
    ax.plot(
        recall, precision, color="#A23B72", lw=2.5,
        label=f"PR curve (AP = {avg_precision:.3f}, AUC = {pr_auc:.3f})",
    )

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curve", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    output = Path(output_path)
    fig.savefig(output, dpi=300, bbox_inches="tight", format=fmt)
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: list[str],
    output_path: str | Path = "confusion_matrix.png",
    fmt: str = "png",
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("white")

    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, shrink=0.8)

    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                fontsize=13,
                color="white" if cm[i, j] > thresh else "black",
            )

    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")

    output = Path(output_path)
    fig.savefig(output, dpi=300, bbox_inches="tight", format=fmt)
    plt.close(fig)


def plot_shap_summary(
    shap_values: np.ndarray,
    feature_names: list[str],
    output_path: str | Path = "shap_summary.png",
    max_display: int = 20,
    fmt: str = "png",
) -> None:
    """Horizontal bar chart of mean |SHAP| per feature (global importance)."""
    mean_shap = np.mean(np.abs(shap_values), axis=0)
    sorted_idx = np.argsort(mean_shap)[::-1][:max_display]

    top_names = [feature_names[i] for i in sorted_idx][::-1]
    top_vals = mean_shap[sorted_idx][::-1]

    fig, ax = plt.subplots(figsize=(10, max(4, len(top_names) * 0.35)))
    fig.patch.set_facecolor("white")

    colors = plt.cm.Reds(np.linspace(0.3, 0.9, len(top_names)))
    ax.barh(range(len(top_names)), top_vals, color=colors, edgecolor="black", linewidth=0.5)

    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names, fontsize=9)
    ax.set_xlabel("Mean |SHAP| (impact on model output)", fontsize=11)
    ax.set_title("SHAP Feature Importance", fontsize=13, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    output = Path(output_path)
    fig.savefig(output, dpi=300, bbox_inches="tight", format=fmt)
    plt.close(fig)


def plot_shap_waterfall(
    shap_values: np.ndarray,
    feature_names: list[str],
    node_idx: int = 0,
    expected_value: float = 0.0,
    output_path: str | Path = "shap_waterfall.png",
    max_display: int = 10,
    fmt: str = "png",
) -> None:
    """Horizontal waterfall chart for a single prediction's SHAP contributions."""
    vals = shap_values[node_idx]
    sorted_idx = np.argsort(np.abs(vals))[::-1][:max_display]

    pos_names = [feature_names[i] for i in sorted_idx]
    pos_vals = vals[sorted_idx]

    fig, ax = plt.subplots(figsize=(10, max(3, len(pos_names) * 0.4)))
    fig.patch.set_facecolor("white")

    cumsum = expected_value
    left = expected_value
    colors = ["#D62728" if v >= 0 else "#2E86AB" for v in pos_vals]

    for i, (name, val) in enumerate(zip(pos_names, pos_vals)):
        ax.barh(i, val, left=left if val >= 0 else left + val,
                height=0.6, color=colors[i], edgecolor="black", linewidth=0.5)
        ax.text(
            left + val / 2, i, f"{name}: {val:+.4f}",
            ha="center" if abs(val) > 0.01 else "left",
            va="center", fontsize=8,
        )
        cumsum += val
        left = cumsum

    ax.set_yticks(range(len(pos_names)))
    ax.set_yticklabels(pos_names, fontsize=9)
    ax.set_xlabel("SHAP value (contribution to root cause probability)", fontsize=11)
    ax.set_title(f"SHAP Waterfall — Node {node_idx}", fontsize=13, fontweight="bold")
    ax.axvline(x=expected_value, color="gray", linestyle="--", linewidth=0.8, label=f"Base: {expected_value:.3f}")
    ax.legend(fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    output = Path(output_path)
    fig.savefig(output, dpi=300, bbox_inches="tight", format=fmt)
    plt.close(fig)
