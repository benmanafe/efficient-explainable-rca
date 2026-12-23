from pathlib import Path

import pandas as pd
import pytest

from src.visualization.experiment_viz import plot_experiment_comparison


@pytest.fixture
def summary_df() -> pd.DataFrame:
    return pd.DataFrame({
        "Experiment": ["exp1_raw", "exp2_graph", "exp3_ranked"],
        "Accuracy": [0.4500, 0.6200, 0.7000],
        "SBERT": [0.6200, 0.7100, 0.7400],
        "RCC": [0.5100, 0.6500, 0.7200],
        "Mean_Lat_ms": [2340.5, 1890.2, 1200.8],
        "Median_Lat_ms": [2100.0, 1750.0, 1100.0],
        "Mean_Tokens": [7850.0, 6200.0, 3800.0],
        "Valid_Rate": [0.8800, 0.9200, 0.9600],
        "N": [50, 50, 50],
    })


class TestPlotExperimentComparison:
    def test_png_output(self, summary_df: pd.DataFrame, tmp_path: Path):
        path = tmp_path / "comparison.png"
        plot_experiment_comparison(summary_df, output_path=path, fmt="png")
        assert path.exists()
        assert path.stat().st_size > 1000

    def test_svg_output(self, summary_df: pd.DataFrame, tmp_path: Path):
        path = tmp_path / "comparison.svg"
        plot_experiment_comparison(summary_df, output_path=path, fmt="svg")
        assert path.exists()
        assert path.stat().st_size > 1000

    def test_two_experiments(self, tmp_path: Path):
        df = pd.DataFrame({
            "Experiment": ["exp1", "exp2"],
            "Accuracy": [0.5, 0.7],
            "SBERT": [0.6, 0.7],
            "RCC": [0.5, 0.7],
            "Mean_Lat_ms": [100.0, 200.0],
            "Median_Lat_ms": [90.0, 180.0],
            "Mean_Tokens": [5000, 4000],
            "Valid_Rate": [0.9, 0.95],
            "N": [10, 10],
        })
        path = tmp_path / "two.png"
        plot_experiment_comparison(df, output_path=path, fmt="png")
        assert path.exists()
        assert path.stat().st_size > 1000

    def test_single_experiment(self, tmp_path: Path):
        df = pd.DataFrame({
            "Experiment": ["exp1"],
            "Accuracy": [0.5],
            "SBERT": [0.6],
            "RCC": [0.5],
            "Mean_Lat_ms": [100.0],
            "Median_Lat_ms": [90.0],
            "Mean_Tokens": [5000],
            "Valid_Rate": [0.9],
            "N": [10],
        })
        path = tmp_path / "single.png"
        plot_experiment_comparison(df, output_path=path, fmt="png")
        assert path.exists()
