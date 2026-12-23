import pandas as pd
import pytest

from src.experiments.metrics import (
    compute_accuracy,
    compute_context_stats,
    compute_latency_stats,
    compute_rcc,
    compute_sbert_similarity,
    compute_valid_rate,
)


def _make_df(
    comp_match: list[bool],
    time_match: list[bool],
    reason_match: list[bool],
    latencies: list[float] | None = None,
    tokens: list[int] | None = None,
    valids: list[bool] | None = None,
    explanations: list[str] | None = None,
) -> pd.DataFrame:
    n = len(comp_match)
    exp_final: list[str] = explanations if explanations is not None else ["test explanation"] * n
    data: dict = {
        "predicted_component": ["svc-a" if m else "svc-z" for m in comp_match],
        "ground_truth_components": [["svc-a"]] * n,
        "predicted_timestamp": [
            "2022-03-20 09:09:06" if m else "1970-01-01 00:00:00"
            for m in time_match
        ],
        "ground_truth_timestamps": [[1647738546]] * n,
        "predicted_reason": ["container CPU load" if m else "wrong" for m in reason_match],
        "ground_truth_reasons": [["container CPU load"]] * n,
        "explanation": exp_final,
        "latency_ms": latencies or [100.0] * n,
        "tokens_used": tokens or [500] * n,
        "valid": valids or [True] * n,
    }
    return pd.DataFrame(data)


class TestComputeAccuracy:
    def test_exact_match(self):
        df = _make_df(comp_match=[True], time_match=[True], reason_match=[True])
        assert compute_accuracy(df) == 1.0

    def test_no_match(self):
        df = _make_df(comp_match=[False], time_match=[False], reason_match=[False])
        assert compute_accuracy(df) == 0.0

    def test_half_match(self):
        df = _make_df(
            comp_match=[True, False], time_match=[True, True], reason_match=[True, True],
        )
        assert compute_accuracy(df) == 0.5

    def test_empty_df(self):
        assert compute_accuracy(pd.DataFrame()) == 0.0


class TestComputeRCC:
    def test_perfect_score(self):
        df = _make_df(
            comp_match=[True], time_match=[True], reason_match=[True],
        )
        assert compute_rcc(df) == 1.0

    def test_only_component_wrong(self):
        df = _make_df(
            comp_match=[False], time_match=[True], reason_match=[True],
        )
        rcc = compute_rcc(df)
        assert rcc == 0.5

    def test_perfect_component_wrong_time_wrong_reason(self):
        df = _make_df(
            comp_match=[True], time_match=[False], reason_match=[False],
        )
        rcc = compute_rcc(df)
        assert rcc == 0.5

    def test_empty_df(self):
        assert compute_rcc(pd.DataFrame()) == 0.0


class TestComputeLatencyStats:
    def test_single_value(self):
        df = _make_df(
            comp_match=[True], time_match=[True], reason_match=[True],
            latencies=[100.0],
        )
        stats = compute_latency_stats(df)
        assert stats["mean_ms"] == 100.0
        assert stats["median_ms"] == 100.0
        assert stats["p95_ms"] == 100.0
        assert stats["p99_ms"] == 100.0

    def test_multiple_values(self):
        vals = list(range(1, 101))
        df = pd.DataFrame({
            "latency_ms": vals,
            "predicted_component": ["svc-a"] * 100,
            "ground_truth_components": [["svc-a"]] * 100,
            "predicted_timestamp": ["2022-03-20 09:09:06"] * 100,
            "ground_truth_timestamps": [[1647738546]] * 100,
            "predicted_reason": ["container CPU load"] * 100,
            "ground_truth_reasons": [["container CPU load"]] * 100,
            "explanation": ["test"] * 100,
            "tokens_used": [500] * 100,
            "valid": [True] * 100,
        })
        stats = compute_latency_stats(df)
        assert stats["mean_ms"] == 50.5
        assert stats["median_ms"] == 50.5
        assert stats["p95_ms"] > 90.0

    def test_empty(self):
        df = pd.DataFrame({"latency_ms": []})
        stats = compute_latency_stats(df)
        assert stats["mean_ms"] == 0.0


class TestComputeContextStats:
    def test_mean_tokens(self):
        df = _make_df(
            comp_match=[True] * 3, time_match=[True] * 3, reason_match=[True] * 3,
            tokens=[100, 200, 300],
        )
        stats = compute_context_stats(df)
        assert stats["mean_tokens"] == 200.0
        assert stats["median_tokens"] == 200.0


class TestComputeValidRate:
    def test_all_valid(self):
        df = _make_df(
            comp_match=[True] * 5, time_match=[True] * 5, reason_match=[True] * 5,
            valids=[True] * 5,
        )
        assert compute_valid_rate(df) == 1.0

    def test_partial_valid(self):
        df = _make_df(
            comp_match=[True] * 5, time_match=[True] * 5, reason_match=[True] * 5,
            valids=[True, True, True, False, False],
        )
        assert compute_valid_rate(df) == 0.6

    def test_none_valid(self):
        df = _make_df(
            comp_match=[True] * 3, time_match=[True] * 3, reason_match=[True] * 3,
            valids=[False] * 3,
        )
        assert compute_valid_rate(df) == 0.0


class TestComputeSBERT:
    def test_returns_float(self):
        df = _make_df(
            comp_match=[True], time_match=[True], reason_match=[True],
            explanations=["The root cause is svc-a due to container CPU load."],
        )
        result = compute_sbert_similarity(df)
        assert isinstance(result, float)
        assert 0.0 <= result <= 1.0

    def test_empty_explanations(self):
        df = pd.DataFrame({
            "explanation": pd.Series([], dtype=object),
        })
        result = compute_sbert_similarity(df)
        assert result == 0.0
