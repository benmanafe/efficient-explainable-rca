from pathlib import Path

import pandas as pd
import pytest

from src.experiments.reporter import ResultReporter


def _make_result(name: str, n: int) -> pd.DataFrame:
    return pd.DataFrame({
        "predicted_component": ["svc-a"] * n,
        "ground_truth_components": [["svc-a"]] * n,
        "predicted_timestamp": ["2022-03-20 09:09:06"] * n,
        "ground_truth_timestamps": [[1647738546]] * n,
        "predicted_reason": ["container CPU load"] * n,
        "ground_truth_reasons": [["container CPU load"]] * n,
        "explanation": ["The root cause is svc-a."] * n,
        "latency_ms": [100.0] * n,
        "tokens_used": [500] * n,
        "valid": [True] * n,
    })


class TestComputeSummary:
    def test_three_experiments_produces_three_rows(self):
        results = {
            "exp1": _make_result("exp1", 5),
            "exp2": _make_result("exp2", 5),
            "exp3": _make_result("exp3", 5),
        }
        summary = ResultReporter.compute_summary(results)
        assert len(summary) == 3

    def test_summary_has_expected_columns(self):
        results = {"test": _make_result("test", 3)}
        summary = ResultReporter.compute_summary(results)
        expected = {"Experiment", "Accuracy", "SBERT", "RCC",
                     "Mean_Lat_ms", "Median_Lat_ms", "Mean_Tokens",
                     "Valid_Rate", "N"}
        assert expected.issubset(set(summary.columns))

    def test_empty_results(self):
        results = {"empty": pd.DataFrame()}
        summary = ResultReporter.compute_summary(results)
        assert len(summary) == 1
        assert summary.iloc[0]["N"] == 0


class TestToLatex:
    def test_produces_string(self):
        results = {"test": _make_result("test", 3)}
        summary = ResultReporter.compute_summary(results)
        latex = ResultReporter.to_latex(summary)
        assert isinstance(latex, str)
        assert "\\begin{table}" in latex
        assert "\\end{table}" in latex

    def test_contains_experiment_names(self):
        results = {"exp1_raw": _make_result("exp1_raw", 3)}
        summary = ResultReporter.compute_summary(results)
        latex = ResultReporter.to_latex(summary)
        assert "exp1_raw" in latex

    def test_has_tabular_environment(self):
        results = {"test": _make_result("test", 3)}
        summary = ResultReporter.compute_summary(results)
        latex = ResultReporter.to_latex(summary)
        assert "\\begin{tabular}" in latex
        assert "\\end{tabular}" in latex


class TestExport:
    def test_exports_csv_and_tex(self, tmp_path: Path):
        results = {"exp": _make_result("exp", 3)}
        summary = ResultReporter.compute_summary(results)
        ResultReporter.export(summary, tmp_path)
        csv_path = tmp_path / "summary.csv"
        tex_path = tmp_path / "summary.tex"
        assert csv_path.exists()
        assert tex_path.exists()

    def test_csv_readable(self, tmp_path: Path):
        results = {"exp": _make_result("exp", 3)}
        summary = ResultReporter.compute_summary(results)
        ResultReporter.export(summary, tmp_path)
        loaded = pd.read_csv(tmp_path / "summary.csv")
        assert len(loaded) == 1
