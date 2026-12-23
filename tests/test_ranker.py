from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.graph.evidence_graph import EvidenceGraph, EvidenceNode, EvidenceEdge
from src.ranking.ranker import EvidenceRanker


@pytest.fixture
def model_and_pipeline(tmp_path: Path) -> tuple[Path, Path, list[str]]:
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler as SS

    np.random.seed(42)
    feature_cols = ["span_count", "avg_duration_us", "error_rate", "call_fan_out"]
    n_samples = 50
    rng = np.random.RandomState(42)
    X = rng.randn(n_samples, len(feature_cols)).astype(np.float64)
    y = np.array([1] * 10 + [0] * 40, dtype=np.int32)

    model = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)
    model.fit(X, y)

    pipeline = Pipeline(steps=[
        ("preprocessor", ColumnTransformer([
            ("numeric", SS(), feature_cols),
        ])),
    ])
    pipeline.fit(pd.DataFrame(X, columns=feature_cols))

    model_path = tmp_path / "evidence_ranker.joblib"
    scaler_path = tmp_path / "feature_scaler.joblib"
    joblib.dump(model, str(model_path))
    joblib.dump(pipeline, str(scaler_path))

    return model_path, scaler_path, feature_cols


import pandas as pd


def _make_test_graph() -> EvidenceGraph:
    g = EvidenceGraph(
        incident_id="test_rank", cloudbed="cloudbed-1",
        window_start=0, window_end=1800,
    )
    g.nodes["svc-a"] = EvidenceNode(
        node_id="svc-a", level="service", span_count=100, avg_duration_us=200.0,
        error_rate=0.5, call_fan_out=2, call_fan_in=0,
        log_total_count=10, log_error_count=3,
    )
    g.nodes["svc-b"] = EvidenceNode(
        node_id="svc-b", level="pod", span_count=50, avg_duration_us=100.0,
        error_rate=0.1, call_fan_out=1, call_fan_in=1,
        log_total_count=5, log_error_count=0,
    )
    g.nodes["svc-c"] = EvidenceNode(
        node_id="svc-c", level="node", span_count=10, avg_duration_us=50.0,
        error_rate=0.0, call_fan_out=0, call_fan_in=1,
        log_total_count=0,
    )
    g.edges.append(EvidenceEdge(source="svc-a", target="svc-b"))
    g.edges.append(EvidenceEdge(source="svc-b", target="svc-c"))
    return g


class TestEvidenceRanker:
    def test_rank_returns_list_of_tuples(self, model_and_pipeline: tuple):
        model_path, scaler_path, _ = model_and_pipeline
        ranker = EvidenceRanker(model_path, scaler_path)
        graph = _make_test_graph()
        result = ranker.rank(graph)
        assert isinstance(result, list)
        assert all(isinstance(x, tuple) and len(x) == 2 for x in result)

    def test_rank_sorted_descending(self, model_and_pipeline: tuple):
        model_path, scaler_path, _ = model_and_pipeline
        ranker = EvidenceRanker(model_path, scaler_path)
        graph = _make_test_graph()
        result = ranker.rank(graph)
        probs = [p for _, p in result]
        assert all(probs[i] >= probs[i + 1] for i in range(len(probs) - 1))

    def test_rank_probabilities_in_range(self, model_and_pipeline: tuple):
        model_path, scaler_path, _ = model_and_pipeline
        ranker = EvidenceRanker(model_path, scaler_path)
        graph = _make_test_graph()
        result = ranker.rank(graph)
        for _, prob in result:
            assert 0.0 <= prob <= 1.0

    def test_rank_returns_all_nodes(self, model_and_pipeline: tuple):
        model_path, scaler_path, _ = model_and_pipeline
        ranker = EvidenceRanker(model_path, scaler_path)
        graph = _make_test_graph()
        result = ranker.rank(graph)
        assert len(result) == 3

    def test_top_k_returns_k_items(self, model_and_pipeline: tuple):
        model_path, scaler_path, _ = model_and_pipeline
        ranker = EvidenceRanker(model_path, scaler_path)
        graph = _make_test_graph()
        top3 = ranker.top_k(graph, 3)
        assert len(top3) == 3

    def test_top_k_smaller_than_n_nodes(self, model_and_pipeline: tuple):
        model_path, scaler_path, _ = model_and_pipeline
        ranker = EvidenceRanker(model_path, scaler_path)
        graph = _make_test_graph()
        top1 = ranker.top_k(graph, 1)
        assert len(top1) == 1

    def test_top_k_larger_than_n_nodes(self, model_and_pipeline: tuple):
        model_path, scaler_path, _ = model_and_pipeline
        ranker = EvidenceRanker(model_path, scaler_path)
        graph = _make_test_graph()
        top10 = ranker.top_k(graph, 10)
        assert len(top10) == 3

    def test_top_k_zero_k(self, model_and_pipeline: tuple):
        model_path, scaler_path, _ = model_and_pipeline
        ranker = EvidenceRanker(model_path, scaler_path)
        graph = _make_test_graph()
        top0 = ranker.top_k(graph, 0)
        assert len(top0) == 0

    def test_empty_graph(self, model_and_pipeline: tuple):
        model_path, scaler_path, _ = model_and_pipeline
        ranker = EvidenceRanker(model_path, scaler_path)
        empty = EvidenceGraph(
            incident_id="empty", cloudbed="cloudbed-1",
            window_start=0, window_end=100,
        )
        result = ranker.rank(empty)
        assert result == []

    def test_node_ids_in_rankings(self, model_and_pipeline: tuple):
        model_path, scaler_path, _ = model_and_pipeline
        ranker = EvidenceRanker(model_path, scaler_path)
        graph = _make_test_graph()
        result = ranker.rank(graph)
        node_ids = {n for n, _ in result}
        assert node_ids == {"svc-a", "svc-b", "svc-c"}

    def test_loads_real_model(self, model_and_pipeline: tuple):
        model_path, scaler_path, _ = model_and_pipeline
        ranker = EvidenceRanker(model_path, scaler_path)
        assert ranker._model is not None
        assert ranker._pipeline is not None

    def test_aligned_features_no_missing(self, model_and_pipeline: tuple):
        model_path, scaler_path, _ = model_and_pipeline
        ranker = EvidenceRanker(model_path, scaler_path)
        graph = _make_test_graph()
        matrix, node_ids, fnames = ranker._feature_extractor.extract_node_features(graph)
        import pandas as pd
        df = pd.DataFrame(matrix, columns=fnames)
        aligned = ranker._align_features(df)
        assert not aligned.isnull().any().any()

    def test_top_k_first_is_best(self, model_and_pipeline: tuple):
        model_path, scaler_path, _ = model_and_pipeline
        ranker = EvidenceRanker(model_path, scaler_path)
        graph = _make_test_graph()
        top1 = ranker.top_k(graph, 1)
        full = ranker.rank(graph)
        assert top1[0] == full[0]


class TestGetPipelineColumns:
    def test_extracts_numeric_columns(self, tmp_path: Path):
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import StandardScaler
        pipeline = Pipeline(steps=[
            ("preprocessor", ColumnTransformer([
                ("num", StandardScaler(), ["a", "b", "c"]),
            ])),
        ])
        rng = np.random.RandomState(42)
        X = rng.randn(10, 3).astype(np.float64)
        df = pd.DataFrame(X, columns=["a", "b", "c"])
        pipeline.fit(df)

        from src.ranking.ranker import EvidenceRanker
        cols = EvidenceRanker._get_pipeline_columns(pipeline)
        assert cols == ["a", "b", "c"]
