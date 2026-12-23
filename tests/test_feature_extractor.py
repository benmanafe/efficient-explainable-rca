import numpy as np
import pytest

from src.graph.evidence_graph import EvidenceGraph, EvidenceNode, EvidenceEdge
from src.graph.feature_extractor import FeatureExtractor


def _make_extractor() -> FeatureExtractor:
    return FeatureExtractor()


def _chain_graph() -> EvidenceGraph:
    g = EvidenceGraph(
        incident_id="chain", cloudbed="cloudbed-1",
        window_start=0, window_end=1800,
    )
    g.nodes["svc-a"] = EvidenceNode(
        node_id="svc-a", level="service", span_count=10,
        avg_duration_us=100.0, error_rate=0.1,
        call_fan_out=1, call_fan_in=0,
        operation_types={"rpc"},
        log_total_count=10, log_error_count=2, log_warn_count=1,
    )
    g.nodes["svc-b"] = EvidenceNode(
        node_id="svc-b", level="pod", span_count=5,
        avg_duration_us=50.0, error_rate=0.0,
        call_fan_out=1, call_fan_in=1,
        operation_types={"rpc", "db"},
        log_total_count=5, log_error_count=0, log_warn_count=0,
    )
    g.nodes["svc-c"] = EvidenceNode(
        node_id="svc-c", level="node", span_count=3,
        avg_duration_us=25.0, error_rate=0.0,
        call_fan_out=0, call_fan_in=1,
        operation_types={"db"},
        log_total_count=2, log_error_count=0, log_warn_count=0,
    )
    g.edges.append(EvidenceEdge(source="svc-a", target="svc-b", call_count=15))
    g.edges.append(EvidenceEdge(source="svc-b", target="svc-c", call_count=10))
    return g


def _graph_with_metrics() -> EvidenceGraph:
    g = EvidenceGraph(
        incident_id="metrics", cloudbed="cloudbed-1",
        window_start=0, window_end=1800,
    )
    g.nodes["svc-a"] = EvidenceNode(
        node_id="svc-a", level="service", span_count=1,
        metric_features={"cpu_mean": 0.5, "mem_mean": 1024.0},
    )
    g.nodes["svc-b"] = EvidenceNode(
        node_id="svc-b", level="pod", span_count=1,
        metric_features={"cpu_mean": 0.8},
    )
    return g


class TestFeatureExtractorNodeFeatures:
    def test_returns_correct_types(self):
        g = _chain_graph()
        ext = _make_extractor()
        matrix, node_ids, feature_names = ext.extract_node_features(g)
        assert isinstance(matrix, np.ndarray)
        assert isinstance(node_ids, list)
        assert isinstance(feature_names, list)

    def test_matrix_shape(self):
        g = _chain_graph()
        ext = _make_extractor()
        matrix, node_ids, feature_names = ext.extract_node_features(g)
        assert matrix.shape[0] == 3
        assert matrix.shape[1] == len(feature_names)

    def test_node_ids_ordered(self):
        g = _chain_graph()
        ext = _make_extractor()
        _, node_ids, _ = ext.extract_node_features(g)
        assert node_ids == ["svc-a", "svc-b", "svc-c"]

    def test_trace_features_match_node(self):
        g = _chain_graph()
        ext = _make_extractor()
        matrix, node_ids, names = ext.extract_node_features(g)
        a_idx = node_ids.index("svc-a")
        assert matrix[a_idx, names.index("span_count")] == 10.0
        assert matrix[a_idx, names.index("avg_duration_us")] == 100.0
        assert matrix[a_idx, names.index("error_rate")] == 0.1
        assert matrix[a_idx, names.index("call_fan_out")] == 1.0
        assert matrix[a_idx, names.index("call_fan_in")] == 0.0
        assert matrix[a_idx, names.index("operation_type_count")] == 1.0

    def test_operation_type_count(self):
        g = _chain_graph()
        ext = _make_extractor()
        matrix, node_ids, names = ext.extract_node_features(g)
        b_idx = node_ids.index("svc-b")
        assert matrix[b_idx, names.index("operation_type_count")] == 2.0

    def test_no_nan_values(self):
        g = _chain_graph()
        ext = _make_extractor()
        matrix, _, _ = ext.extract_node_features(g)
        assert not np.any(np.isnan(matrix))

    def test_feature_names_human_readable(self):
        g = _chain_graph()
        ext = _make_extractor()
        _, _, names = ext.extract_node_features(g)
        assert all("_" in n or len(n) > 2 for n in names)

    def test_metric_features_included(self):
        g = _graph_with_metrics()
        ext = _make_extractor()
        matrix, node_ids, names = ext.extract_node_features(g)
        assert "cpu_mean" in names
        assert "mem_mean" in names
        a_idx = node_ids.index("svc-a")
        assert matrix[a_idx, names.index("cpu_mean")] == 0.5
        assert matrix[a_idx, names.index("mem_mean")] == 1024.0

    def test_missing_metric_defaults_zero(self):
        g = _graph_with_metrics()
        ext = _make_extractor()
        matrix, node_ids, names = ext.extract_node_features(g)
        b_idx = node_ids.index("svc-b")
        assert matrix[b_idx, names.index("mem_mean")] == 0.0


class TestFeatureExtractorLogFeatures:
    def test_log_error_ratio(self):
        g = _chain_graph()
        ext = _make_extractor()
        matrix, node_ids, names = ext.extract_node_features(g)
        a_idx = node_ids.index("svc-a")
        assert matrix[a_idx, names.index("log_error_ratio")] == 0.2
        assert matrix[a_idx, names.index("log_warn_ratio")] == 0.1

    def test_log_density(self):
        g = _chain_graph()
        ext = _make_extractor()
        matrix, node_ids, names = ext.extract_node_features(g)
        a_idx = node_ids.index("svc-a")
        expected = 10.0 / 30.0
        assert matrix[a_idx, names.index("log_density")] == expected

    def test_zero_logs_gives_zero_ratios(self):
        g = _chain_graph()
        ext = _make_extractor()
        matrix, node_ids, names = ext.extract_node_features(g)
        c_idx = node_ids.index("svc-c")
        assert matrix[c_idx, names.index("log_error_ratio")] == 0.0
        assert matrix[c_idx, names.index("log_warn_ratio")] == 0.0
        assert matrix[c_idx, names.index("log_density")] == pytest.approx(2.0 / 30.0)


class TestFeatureExtractorTopology:
    def test_depth_chain(self):
        g = _chain_graph()
        ext = _make_extractor()
        matrix, node_ids, names = ext.extract_node_features(g)
        a_idx = node_ids.index("svc-a")
        b_idx = node_ids.index("svc-b")
        c_idx = node_ids.index("svc-c")
        assert matrix[a_idx, names.index("depth_from_root")] == 0.0
        assert matrix[b_idx, names.index("depth_from_root")] == 1.0
        assert matrix[c_idx, names.index("depth_from_root")] == 2.0

    def test_is_root_and_is_leaf_in_chain(self):
        g = _chain_graph()
        ext = _make_extractor()
        matrix, node_ids, names = ext.extract_node_features(g)
        a_idx = node_ids.index("svc-a")
        c_idx = node_ids.index("svc-c")
        assert matrix[a_idx, names.index("is_root")] == 1.0
        assert matrix[a_idx, names.index("is_leaf")] == 0.0
        assert matrix[c_idx, names.index("is_leaf")] == 1.0

    def test_cycle_does_not_crash(self):
        g = EvidenceGraph(
            incident_id="cycle", cloudbed="cloudbed-1",
            window_start=0, window_end=100,
        )
        g.nodes["a"] = EvidenceNode(node_id="a", level="service")
        g.nodes["b"] = EvidenceNode(node_id="b", level="service")
        g.edges.append(EvidenceEdge(source="a", target="b"))
        g.edges.append(EvidenceEdge(source="b", target="a"))
        ext = _make_extractor()
        matrix, _, _ = ext.extract_node_features(g)
        assert not np.any(np.isnan(matrix))


class TestFeatureExtractorIdentity:
    def test_one_hot_level_pod(self):
        g = _chain_graph()
        ext = _make_extractor()
        matrix, node_ids, names = ext.extract_node_features(g)
        b_idx = node_ids.index("svc-b")
        assert matrix[b_idx, names.index("level_pod")] == 1.0
        assert matrix[b_idx, names.index("level_node")] == 0.0
        assert matrix[b_idx, names.index("level_service")] == 0.0

    def test_one_hot_level_service(self):
        g = _chain_graph()
        ext = _make_extractor()
        matrix, node_ids, names = ext.extract_node_features(g)
        a_idx = node_ids.index("svc-a")
        assert matrix[a_idx, names.index("level_service")] == 1.0

    def test_one_hot_mutually_exclusive(self):
        g = _chain_graph()
        ext = _make_extractor()
        matrix, node_ids, names = ext.extract_node_features(g)
        for idx in range(len(node_ids)):
            total = (
                matrix[idx, names.index("level_pod")]
                + matrix[idx, names.index("level_node")]
                + matrix[idx, names.index("level_service")]
            )
            assert total == 1.0


class TestFeatureExtractorEdgeFeatures:
    def test_edge_matrix_shape(self):
        g = _chain_graph()
        ext = _make_extractor()
        matrix, edge_keys, names = ext.extract_edge_features(g)
        assert matrix.shape[0] == 2
        assert matrix.shape[1] == len(names)

    def test_edge_keys(self):
        g = _chain_graph()
        ext = _make_extractor()
        _, edge_keys, _ = ext.extract_edge_features(g)
        assert ("svc-a", "svc-b") in edge_keys
        assert ("svc-b", "svc-c") in edge_keys

    def test_edge_feature_names(self):
        ext = _make_extractor()
        expected = ["call_count", "avg_latency_us", "error_count",
                     "error_rate", "avg_duration_us"]
        assert ext.extract_edge_features(_chain_graph())[2] == expected

    def test_empty_graph_edges(self):
        g = EvidenceGraph(
            incident_id="empty", cloudbed="cloudbed-1",
            window_start=0, window_end=100,
        )
        ext = _make_extractor()
        matrix, edge_keys, names = ext.extract_edge_features(g)
        assert matrix.shape[0] == 0
        assert len(edge_keys) == 0


class TestFeatureExtractorComputeTopological:
    def test_single_node_graph(self):
        g = EvidenceGraph(
            incident_id="single", cloudbed="cloudbed-1",
            window_start=0, window_end=100,
        )
        g.nodes["a"] = EvidenceNode(node_id="a", level="service")

        ext = _make_extractor()
        ext.compute_topological(g)

        assert g.nodes["a"].depth_from_root == 0
        assert g.nodes["a"].is_root is False
        assert g.nodes["a"].is_leaf is False
        assert g.nodes["a"].in_degree == 0
        assert g.nodes["a"].out_degree == 0

    def test_diamond_graph_depth(self):
        g = EvidenceGraph(
            incident_id="diamond", cloudbed="cloudbed-1",
            window_start=0, window_end=100,
        )
        g.nodes["root"] = EvidenceNode(node_id="root", level="service")
        g.nodes["mid1"] = EvidenceNode(node_id="mid1", level="service")
        g.nodes["mid2"] = EvidenceNode(node_id="mid2", level="service")
        g.nodes["leaf"] = EvidenceNode(node_id="leaf", level="service")

        g.edges.append(EvidenceEdge(source="root", target="mid1"))
        g.edges.append(EvidenceEdge(source="root", target="mid2"))
        g.edges.append(EvidenceEdge(source="mid1", target="leaf"))
        g.edges.append(EvidenceEdge(source="mid2", target="leaf"))

        ext = _make_extractor()
        ext.compute_topological(g)

        assert g.nodes["root"].depth_from_root == 0
        assert g.nodes["mid1"].depth_from_root == 1
        assert g.nodes["mid2"].depth_from_root == 1
        assert g.nodes["leaf"].depth_from_root == 2


class TestFeatureExtractorIsolatedNode:
    def test_node_with_no_spans(self):
        g = EvidenceGraph(
            incident_id="no_spans", cloudbed="cloudbed-1",
            window_start=0, window_end=100,
        )
        g.nodes["orphan"] = EvidenceNode(node_id="orphan", level="service")

        ext = _make_extractor()
        matrix, node_ids, names = ext.extract_node_features(g)
        idx = node_ids.index("orphan")
        assert matrix[idx, names.index("span_count")] == 0.0
        assert matrix[idx, names.index("error_rate")] == 0.0
        assert not np.any(np.isnan(matrix[idx]))

    def test_node_no_metrics_no_logs(self):
        g = EvidenceGraph(
            incident_id="bare", cloudbed="cloudbed-1",
            window_start=0, window_end=1800,
        )
        g.nodes["a"] = EvidenceNode(node_id="a", level="service", span_count=1)

        ext = _make_extractor()
        matrix, _, names = ext.extract_node_features(g)
        a_idx = 0
        metric_cols = [i for i, n in enumerate(names) if not n.startswith(("log_", "level_", "in_", "out_", "depth_", "is_", "span_", "avg_", "error_", "call_", "operation_")) and n not in FeatureExtractor.TRACE_FEATURES + FeatureExtractor.LOG_FEATURES + FeatureExtractor.TOPOLOGY_FEATURES + FeatureExtractor.LEVEL_FEATURES]
        for col in metric_cols:
            assert matrix[a_idx, col] == 0.0, f"{names[col]} should be 0"
