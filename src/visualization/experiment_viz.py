from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

matplotlib.use("Agg")

EXPERIMENT_COLORS = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD"]
_SHORT_LABELS = {
    "exp1_raw_telemetry_llm": "Exp 1: Raw LLM",
    "exp2_evidence_graph_llm": "Exp 2: Graph LLM",
    "exp3_ranked_evidence_llm": "Exp 3: Ranked LLM",
}


def _get_labels(summary: pd.DataFrame) -> list[str]:
    return [
        _SHORT_LABELS.get(name, name)
        for name in summary["Experiment"].tolist()
    ]


def plot_experiment_comparison(
    summary_df: pd.DataFrame,
    output_path: str | Path = "experiment_comparison.png",
    fmt: str = "png",
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor("white")
    fig.suptitle("Experiment Comparison", fontsize=16, fontweight="bold", y=0.98)

    labels = _get_labels(summary_df)
    _plot_accuracy_rcc(axes[0, 0], summary_df, labels)
    _plot_latency(axes[0, 1], summary_df, labels)
    _plot_token_usage(axes[1, 0], summary_df, labels)
    _plot_valid_rate(axes[1, 1], summary_df, labels)

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    output = Path(output_path)
    fig.savefig(output, dpi=300, bbox_inches="tight", format=fmt)
    plt.close(fig)


def _plot_accuracy_rcc(ax, summary: pd.DataFrame, labels: list[str]) -> None:
    x = np.arange(len(summary))
    width = 0.35

    acc = summary["Accuracy"].values.astype(float)
    rcc = summary["RCC"].values.astype(float)

    bar_colors = EXPERIMENT_COLORS[:len(summary)]
    ax.bar(x - width / 2, acc, width, color=bar_colors, edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.bar(x + width / 2, rcc, width, color=bar_colors, edgecolor="black", linewidth=0.5, alpha=0.5, hatch="//")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=15, ha="right")
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Accuracy & RCC", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.legend(["Accuracy", "RCC"], fontsize=9, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i in range(len(summary)):
        ax.text(i - width / 2, acc[i] + 0.02, f"{acc[i]:.3f}", ha="center", va="bottom", fontsize=7)
        ax.text(i + width / 2, rcc[i] + 0.02, f"{rcc[i]:.3f}", ha="center", va="bottom", fontsize=7)


def _plot_latency(ax, summary: pd.DataFrame, labels: list[str]) -> None:
    x = np.arange(len(summary))
    width = 0.25
    bar_colors = EXPERIMENT_COLORS[:len(summary)]

    mean_vals = summary["Mean_Lat_ms"].values.astype(float)
    median_vals = summary["Median_Lat_ms"].values.astype(float)

    ax.bar(x - width, mean_vals, width, color=bar_colors, edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.bar(x, median_vals, width, color=bar_colors, edgecolor="black", linewidth=0.5, alpha=0.5, hatch="//")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=15, ha="right")
    ax.set_ylabel("Latency (ms)", fontsize=11)
    ax.set_title("Response Latency", fontsize=12, fontweight="bold")
    ax.legend(["Mean", "Median"], fontsize=9, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_token_usage(ax, summary: pd.DataFrame, labels: list[str]) -> None:
    x = np.arange(len(summary))
    width = 0.35
    bar_colors = EXPERIMENT_COLORS[:len(summary)]

    mean_tokens = summary["Mean_Tokens"].values.astype(float)
    median_tokens = [0.0] * len(summary)
    if "Median_Tokens" in summary.columns:
        median_tokens = summary["Median_Tokens"].values.astype(float)

    ax.bar(x - width / 2, mean_tokens, width, color=bar_colors, edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.bar(x + width / 2, median_tokens, width, color=bar_colors, edgecolor="black", linewidth=0.5, alpha=0.5, hatch="//")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=15, ha="right")
    ax.set_ylabel("Tokens", fontsize=11)
    ax.set_title("Context Token Usage", fontsize=12, fontweight="bold")
    ax.legend(["Mean", "Median"], fontsize=9, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _plot_valid_rate(ax, summary: pd.DataFrame, labels: list[str]) -> None:
    x = np.arange(len(summary))
    width = 0.5
    bar_colors = EXPERIMENT_COLORS[:len(summary)]

    valid_rates = summary["Valid_Rate"].values.astype(float)

    ax.bar(x, valid_rates, width, color=bar_colors, edgecolor="black", linewidth=0.5, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8, rotation=15, ha="right")
    ax.set_ylabel("Valid Rate", fontsize=11)
    ax.set_title("Response Validity Rate", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    for i in range(len(summary)):
        ax.text(i, valid_rates[i] + 0.02, f"{valid_rates[i]:.3f}", ha="center", va="bottom", fontsize=9)
