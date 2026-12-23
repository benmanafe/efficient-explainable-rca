import pytest
import networkx as nx

from src.graph.evidence_graph import EvidenceNode, EvidenceEdge, EvidenceGraph


class TestEvidenceNode:
    def test_minimal_construction(self):
        node = EvidenceNode(node_id="shippingservice-1")
        assert node.node_id == "shippingservice-1"
        assert node.level == "service"
        assert node.span_count == 0
        assert node.is_root_cause is False

    def test_hashable(self):
        node = EvidenceNode(node_id="node-1")
        s = {node}
        assert len(s) == 1

    def test_set_fields(self):
        node = EvidenceNode(
            node_id="shippingservice-1",
            level="pod",
            span_count=10,
            error_count=2,
            error_rate=0.2,
            is_root_cause=True,
            root_cause_reason="container read I/O load",
        )
        assert node.level == "pod"
        assert node.span_count == 10
        assert node.error_rate == 0.2
        assert node.is_root_cause is True


class TestEvidenceEdge:
    def test_minimal_construction(self):
        edge = EvidenceEdge(source="frontend-0", target="shippingservice-1")
        assert edge.source == "frontend-0"
        assert edge.target == "shippingservice-1"
        assert edge.call_count == 0

    def test_set_fields(self):
        edge = EvidenceEdge(
            source="a", target="b", call_count=10,
            avg_latency_us=100.0, error_rate=0.05,
        )
        assert edge.call_count == 10
        assert edge.avg_latency_us == 100.0


class TestEvidenceGraph:
    def test_empty_graph(self):
        g = EvidenceGraph(
            incident_id="test", cloudbed="cloudbed-1",
            window_start=0, window_end=100,
        )
        assert len(g.nodes) == 0
        assert len(g.edges) == 0
        s = g.summary()
        assert s["n_nodes"] == 0
        assert s["n_edges"] == 0

    def test_add_node_and_build_nx(self):
        g = EvidenceGraph(
            incident_id="test", cloudbed="cloudbed-1",
            window_start=0, window_end=100,
        )
        g.nodes["svc-a"] = EvidenceNode(node_id="svc-a", level="service", span_count=5)
        g.nodes["svc-b"] = EvidenceNode(node_id="svc-b", level="service", span_count=3)
        g.edges.append(EvidenceEdge(source="svc-a", target="svc-b", call_count=10))

        nxg = g.build_nx()
        assert isinstance(nxg, nx.DiGraph)
        assert nxg.number_of_nodes() == 2
        assert nxg.number_of_edges() == 1
        assert nxg.has_edge("svc-a", "svc-b")

    def test_build_nx_caches(self):
        g = EvidenceGraph(
            incident_id="test", cloudbed="cloudbed-1",
            window_start=0, window_end=100,
        )
        g.nodes["x"] = EvidenceNode(node_id="x")
        nx1 = g.build_nx()
        nx2 = g.build_nx()
        assert nx1 is nx2

    def test_summary_counts(self):
        g = EvidenceGraph(
            incident_id="test", cloudbed="cloudbed-1",
            window_start=0, window_end=100,
        )
        g.nodes["a"] = EvidenceNode(node_id="a")
        g.nodes["b"] = EvidenceNode(node_id="b")
        g.edges.append(EvidenceEdge(source="a", target="b"))
        g.trace_ids.add("trace_1")
        g.root_cause_nodes.append("b")
        s = g.summary()
        assert s["n_nodes"] == 2
        assert s["n_edges"] == 1
        assert s["n_traces"] == 1
        assert s["n_root_causes"] == 1

    def test_build_nx_node_attributes(self):
        g = EvidenceGraph(
            incident_id="test", cloudbed="cloudbed-1",
            window_start=0, window_end=100,
        )
        g.nodes["svc"] = EvidenceNode(
            node_id="svc", level="pod", span_count=10, is_root_cause=True,
        )
        nxg = g.build_nx()
        attrs = nxg.nodes["svc"]
        assert attrs["level"] == "pod"
        assert attrs["span_count"] == 10
        assert attrs["is_root_cause"] is True

    def test_build_nx_edge_attributes(self):
        g = EvidenceGraph(
            incident_id="test", cloudbed="cloudbed-1",
            window_start=0, window_end=100,
        )
        g.nodes["a"] = EvidenceNode(node_id="a")
        g.nodes["b"] = EvidenceNode(node_id="b")
        g.edges.append(EvidenceEdge(
            source="a", target="b", call_count=5, avg_latency_us=10.0,
        ))
        nxg = g.build_nx()
        attrs = nxg.edges["a", "b"]
        assert attrs["call_count"] == 5
        assert attrs["avg_latency_us"] == 10.0
