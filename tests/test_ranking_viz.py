from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import precision_recall_curve, roc_curve

from src.visualization.ranking_viz import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_pr_curve,
    plot_roc_curve,
)


class TestPlotFeatureImportance:
    def test_output_file_created(self, tmp_path: Path):
        names = [f"feature_{i}" for i in range(30)]
        importances = np.abs(np.random.randn(30))
        path = tmp_path / "importance.png"
        plot_feature_importance(names, importances, output_path=path, fmt="png")
        assert path.exists()
        assert path.stat().st_size > 1000

    def test_top_n_respected(self, tmp_path: Path):
        names = [f"feature_{i}" for i in range(50)]
        importances = np.abs(np.random.randn(50))
        path = tmp_path / "top10.png"
        plot_feature_importance(names, importances, output_path=path, top_n=10, fmt="png")
        assert path.exists()

    def test_svg_export(self, tmp_path: Path):
        names = ["a", "b", "c"]
        importances = np.array([0.5, 0.3, 0.1])
        path = tmp_path / "importance.svg"
        plot_feature_importance(names, importances, output_path=path, fmt="svg")
        assert path.exists()

    def test_single_feature(self, tmp_path: Path):
        path = tmp_path / "single.png"
        plot_feature_importance(["only"], np.array([1.0]), output_path=path, fmt="png")
        assert path.exists()


class TestPlotROCCurve:
    def test_output_file_created(self, tmp_path: Path):
        rng = np.random.RandomState(42)
        y_true = np.array([0] * 50 + [1] * 50)
        y_score = np.concatenate([rng.randn(50) * 0.5, rng.randn(50) * 0.5 + 1.0])
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = 0.85
        path = tmp_path / "roc.png"
        plot_roc_curve(fpr, tpr, roc_auc, output_path=path, fmt="png")
        assert path.exists()
        assert path.stat().st_size > 1000

    def test_diagonal_baseline(self, tmp_path: Path):
        fpr = np.array([0.0, 1.0])
        tpr = np.array([0.0, 1.0])
        path = tmp_path / "diag.png"
        plot_roc_curve(fpr, tpr, 0.5, output_path=path, fmt="png")
        assert path.exists()

    def test_svg_export(self, tmp_path: Path):
        fpr = np.array([0.0, 0.5, 1.0])
        tpr = np.array([0.0, 0.8, 1.0])
        path = tmp_path / "roc.svg"
        plot_roc_curve(fpr, tpr, 0.9, output_path=path, fmt="svg")
        assert path.exists()


class TestPlotPRCurve:
    def test_output_file_created(self, tmp_path: Path):
        rng = np.random.RandomState(42)
        y_true = np.array([0] * 50 + [1] * 50)
        y_score = np.concatenate([rng.randn(50) * 0.5, rng.randn(50) * 0.5 + 1.0])
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        avg_precision = 0.75
        path = tmp_path / "pr.png"
        plot_pr_curve(precision, recall, avg_precision, output_path=path, fmt="png")
        assert path.exists()
        assert path.stat().st_size > 1000

    def test_svg_export(self, tmp_path: Path):
        precision = np.array([1.0, 0.8, 0.6, 0.0])
        recall = np.array([0.0, 0.5, 0.8, 1.0])
        path = tmp_path / "pr.svg"
        plot_pr_curve(precision, recall, 0.7, output_path=path, fmt="svg")
        assert path.exists()


class TestPlotConfusionMatrix:
    def test_output_file_created(self, tmp_path: Path):
        cm = np.array([[50, 10], [5, 35]])
        path = tmp_path / "cm.png"
        plot_confusion_matrix(cm, ["Normal", "Root Cause"], output_path=path, fmt="png")
        assert path.exists()
        assert path.stat().st_size > 1000

    def test_binary_matrix(self, tmp_path: Path):
        cm = np.array([[100, 0], [0, 100]])
        path = tmp_path / "cm_perfect.png"
        plot_confusion_matrix(cm, ["Neg", "Pos"], output_path=path, fmt="png")
        assert path.exists()

    def test_single_class(self, tmp_path: Path):
        cm = np.array([[100]])
        path = tmp_path / "cm_single.png"
        plot_confusion_matrix(cm, ["Only"], output_path=path, fmt="png")
        assert path.exists()
