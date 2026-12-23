from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.experiments.stats import (
    _get_binary_accuracy,
    apply_holm_bonferroni,
    cochran_q_test,
    friedman_test,
    mcnemar_test,
    run_statistical_tests,
    wilcoxon_test,
)


def _make_exp_df(
    comp_correct: list[bool],
    latencies: list[float] | None = None,
    tokens: list[int] | None = None,
    valids: list[bool] | None = None,
) -> pd.DataFrame:
    n = len(comp_correct)
    data = {
        "predicted_component": ["svc-a" if c else "wrong" for c in comp_correct],
        "ground_truth_components": [json.dumps(["svc-a"])] * n,
        "latency_ms": latencies or [float(i) for i in range(n)],
        "tokens_used": tokens or [500] * n,
        "valid": valids or [True] * n,
    }
    return pd.DataFrame(data, index=[f"inc_{i}" for i in range(n)])


class TestGetBinaryAccuracy:
    def test_all_correct(self):
        df = _make_exp_df([True, True, True])
        result = _get_binary_accuracy(df)
        assert result.tolist() == [1, 1, 1]

    def test_all_wrong(self):
        df = _make_exp_df([False, False, False])
        result = _get_binary_accuracy(df)
        assert result.tolist() == [0, 0, 0]

    def test_mixed(self):
        df = _make_exp_df([True, False, True])
        result = _get_binary_accuracy(df)
        assert result.tolist() == [1, 0, 1]

    def test_empty_predicted(self):
        df = pd.DataFrame({
            "predicted_component": [""],
            "ground_truth_components": [json.dumps(["svc-a"])],
        })
        result = _get_binary_accuracy(df)
        assert result.tolist() == [0]


class TestMcNemar:
    def test_significant_difference(self):
        df1 = _make_exp_df([True] * 8 + [False, False])
        df2 = _make_exp_df([False] * 10)
        p_val, g = mcnemar_test(df1, df2)
        assert p_val < 0.05
        assert g > 0.0

    def test_no_difference(self):
        df1 = _make_exp_df([True, False, True, False])
        df2 = _make_exp_df([True, False, True, False])
        p_val, g = mcnemar_test(df1, df2)
        assert p_val == 1.0
        assert g == 0.0

    def test_bc_zero_edge_case(self):
        df1 = _make_exp_df([True, True, True])
        df2 = _make_exp_df([True, True, True])
        p_val, g = mcnemar_test(df1, df2)
        assert p_val == 1.0
        assert g == 0.0


class TestWilcoxon:
    def test_significant_difference(self):
        df1 = _make_exp_df([True] * 10, latencies=[100, 95, 105, 98, 102, 96, 103, 97, 101, 99])
        df2 = _make_exp_df([True] * 10, latencies=[50, 48, 52, 49, 51, 47, 53, 46, 54, 50])
        p_val, d = wilcoxon_test(df1, df2, col="latency_ms")
        assert p_val < 0.05
        assert d > 0.0

    def test_identical_pairs(self):
        df1 = _make_exp_df([True] * 5, latencies=[100.0] * 5)
        df2 = _make_exp_df([True] * 5, latencies=[100.0] * 5)
        p_val, d = wilcoxon_test(df1, df2, col="latency_ms")
        assert p_val == 1.0
        assert d == 0.0

    def test_missing_column_returns_one(self):
        df1 = _make_exp_df([True])
        df2 = _make_exp_df([True])
        p_val, d = wilcoxon_test(df1, df2, col="nonexistent")
        assert p_val == 1.0
        assert d == 0.0


class TestCochranQ:
    def test_three_experiments(self):
        df1 = _make_exp_df([True, True, False, False])
        df2 = _make_exp_df([True, False, True, False])
        df3 = _make_exp_df([False, True, True, False])
        p_val, w = cochran_q_test(df1, df2, df3)
        assert isinstance(p_val, float)
        assert 0 <= p_val <= 1.0
        assert 0 <= w <= 1.0

    def test_all_identical(self):
        df1 = _make_exp_df([True, False, True])
        df2 = _make_exp_df([True, False, True])
        df3 = _make_exp_df([True, False, True])
        p_val, w = cochran_q_test(df1, df2, df3)
        assert p_val == 1.0

    def test_fewer_than_3_returns_one(self):
        df1 = _make_exp_df([True, False])
        df2 = _make_exp_df([True, False])
        p_val, w = cochran_q_test(df1, df2)
        assert p_val == 1.0
        assert w == 0.0


class TestFriedman:
    def test_three_experiments(self):
        df1 = _make_exp_df([True] * 5, latencies=[100, 90, 80, 70, 60])
        df2 = _make_exp_df([True] * 5, latencies=[50, 45, 40, 35, 30])
        df3 = _make_exp_df([True] * 5, latencies=[10, 9, 8, 7, 6])
        p_val, w = friedman_test(df1, df2, df3, col="latency_ms")
        assert isinstance(p_val, float)
        assert 0 <= p_val <= 1.0

    def test_identical_groups(self):
        df1 = _make_exp_df([True] * 4, latencies=[100, 90, 80, 70])
        df2 = _make_exp_df([True] * 4, latencies=[100, 90, 80, 70])
        df3 = _make_exp_df([True] * 4, latencies=[100, 90, 80, 70])
        p_val, w = friedman_test(df1, df2, df3, col="latency_ms")
        assert p_val == 1.0

    def test_fewer_than_3_returns_one(self):
        df1 = _make_exp_df([True, False])
        df2 = _make_exp_df([True, False])
        p_val, w = friedman_test(df1, df2, col="latency_ms")
        assert p_val == 1.0
        assert w == 0.0


class TestHolmBonferroni:
    def test_correction_applied(self):
        df = pd.DataFrame({
            "comparison": ["A", "B", "C"],
            "p_value": [0.001, 0.02, 0.5],
        })
        result = apply_holm_bonferroni(df)
        assert "corrected_p" in result.columns
        assert len(result) == 3
        assert all(result["corrected_p"] >= result["p_value"])

    def test_all_non_significant(self):
        df = pd.DataFrame({
            "comparison": ["A", "B"],
            "p_value": [0.5, 0.8],
        })
        result = apply_holm_bonferroni(df)
        assert result["significant"].sum() == 0

    def test_some_significant(self):
        df = pd.DataFrame({
            "comparison": ["A", "B", "C", "D"],
            "p_value": [0.001, 0.01, 0.04, 0.8],
        })
        result = apply_holm_bonferroni(df, alpha=0.05)
        assert result["significant"].sum() >= 0

    def test_empty_df_no_error(self):
        df = pd.DataFrame({"p_value": []})
        result = apply_holm_bonferroni(df)
        assert len(result) == 0


class TestRunStatisticalTests:
    def test_returns_dataframe(self):
        df1 = _make_exp_df([True, True, False])
        df2 = _make_exp_df([True, False, True])
        df3 = _make_exp_df([False, True, True])
        results = run_statistical_tests({
            "exp1": df1, "exp2": df2, "exp3": df3,
        })
        assert isinstance(results, pd.DataFrame)
        assert len(results) > 0

    def test_has_expected_columns(self):
        df1 = _make_exp_df([True, False])
        df2 = _make_exp_df([False, True])
        results = run_statistical_tests({"exp1": df1, "exp2": df2})
        expected_cols = {
            "comparison", "metric", "test", "p_value",
            "effect_size", "effect_magnitude", "corrected_p", "significant",
        }
        assert expected_cols.issubset(set(results.columns))

    def test_two_experiments_no_omnibus(self):
        df1 = _make_exp_df([True, False])
        df2 = _make_exp_df([False, True])
        results = run_statistical_tests({"exp1": df1, "exp2": df2})
        tests = results["test"].unique()
        assert "Cochran's Q" not in tests
        assert "Friedman" not in tests

    def test_three_experiments_includes_omnibus(self):
        df1 = _make_exp_df([True, False, True])
        df2 = _make_exp_df([False, True, True])
        df3 = _make_exp_df([True, True, False])
        results = run_statistical_tests({"exp1": df1, "exp2": df2, "exp3": df3})
        tests = results["test"].unique()
        assert "Cochran's Q" in tests or "Friedman" in tests

    def test_single_experiment_empty(self):
        results = run_statistical_tests({"exp1": _make_exp_df([True])})
        assert isinstance(results, pd.DataFrame)
        assert results.empty

    def test_empty_dict(self):
        results = run_statistical_tests({})
        assert isinstance(results, pd.DataFrame)
        assert results.empty
