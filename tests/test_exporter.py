import tempfile
from pathlib import Path

import networkx as nx

from src.graph.evidence_graph import EvidenceGraph, EvidenceNode, EvidenceEdge
from src.graph.exporter import GraphExporter


def _make_test_graph() -> EvidenceGraph:
    g = EvidenceGraph(
        incident_id="test_export",
        cloudbed="cloudbed-1",
        window_start=100,
        window_end=200,
    )
    g.nodes["svc-a"] = EvidenceNode(
        node_id="svc-a", level="service", span_count=10, is_root_cause=True,
    )
    g.nodes["svc-b"] = EvidenceNode(
        node_id="svc-b", level="pod", span_count=5,
    )
    g.edges.append(EvidenceEdge(
        source="svc-a", target="svc-b", call_count=42, avg_latency_us=100.0,
        error_rate=0.05,
    ))
    g.root_cause_nodes.append("svc-a")
    g.trace_ids.add("t1")
    return g


class TestGraphExporter:
    def test_joblib_round_trip(self, tmp_path: Path):
        graph = _make_test_graph()
        path = tmp_path / "graph.joblib"
        GraphExporter.to_joblib(graph, path)
        assert path.exists()
        loaded = GraphExporter.from_joblib(path)
        assert isinstance(loaded, EvidenceGraph)
        assert loaded.incident_id == "test_export"
        assert len(loaded.nodes) == 2
        assert len(loaded.edges) == 1
        assert loaded.nodes["svc-a"].is_root_cause is True
        assert loaded.nodes["svc-a"].span_count == 10
        assert loaded.edges[0].call_count == 42
        assert loaded.edges[0].avg_latency_us == 100.0

    def test_graphml_export(self, tmp_path: Path):
        graph = _make_test_graph()
        path = tmp_path / "graph.graphml"
        GraphExporter.to_graphml(graph, path)
        assert path.exists()
        nxg = nx.read_graphml(str(path))
        assert nxg.number_of_nodes() == 2
        assert nxg.number_of_edges() == 1
        assert nxg.has_node("svc-a")
        assert nxg.has_node("svc-b")
        assert nxg.has_edge("svc-a", "svc-b")

    def test_graphml_node_attributes(self, tmp_path: Path):
        graph = _make_test_graph()
        path = tmp_path / "graph.graphml"
        GraphExporter.to_graphml(graph, path)
        nxg = nx.read_graphml(str(path))
        assert int(nxg.nodes["svc-a"]["span_count"]) == 10
        assert nxg.nodes["svc-a"]["is_root_cause"] == True
        assert nxg.nodes["svc-b"]["level"] == "pod"

    def test_graphml_edge_attributes(self, tmp_path: Path):
        graph = _make_test_graph()
        path = tmp_path / "graph.graphml"
        GraphExporter.to_graphml(graph, path)
        nxg = nx.read_graphml(str(path))
        edge_data = nxg.get_edge_data("svc-a", "svc-b")
        assert int(edge_data["call_count"]) == 42
        assert float(edge_data["avg_latency_us"]) == 100.0

    def test_empty_graph_export(self, tmp_path: Path):
        graph = EvidenceGraph(
            incident_id="empty", cloudbed="cloudbed-1",
            window_start=0, window_end=0,
        )
        path = tmp_path / "empty.joblib"
        GraphExporter.to_joblib(graph, path)
        loaded = GraphExporter.from_joblib(path)
        assert len(loaded.nodes) == 0

    def test_joblib_preserves_root_causes(self, tmp_path: Path):
        graph = _make_test_graph()
        path = tmp_path / "graph.joblib"
        GraphExporter.to_joblib(graph, path)
        loaded = GraphExporter.from_joblib(path)
        assert loaded.root_cause_nodes == ["svc-a"]
        assert loaded.trace_ids == {"t1"}
