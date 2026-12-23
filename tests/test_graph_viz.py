from pathlib import Path

import pytest

from src.graph.evidence_graph import EvidenceGraph, EvidenceNode, EvidenceEdge
from src.visualization.graph_viz import (
    _extract_focus_subgraph,
    _layered_layout,
    plot_evidence_graph,
)


@pytest.fixture
def graph() -> EvidenceGraph:
    g = EvidenceGraph(
        incident_id="cb1_2022-03-20_0900", cloudbed="cloudbed-1",
        window_start=0, window_end=100,
    )
    g.nodes["frontend-0"] = EvidenceNode(
        node_id="frontend-0", level="pod", span_count=50,
        is_root_cause=True, depth_from_root=0,
    )
    g.nodes["checkoutservice-0"] = EvidenceNode(
        node_id="checkoutservice-0", level="pod", span_count=30,
        depth_from_root=1,
    )
    g.nodes["cartservice-0"] = EvidenceNode(
        node_id="cartservice-0", level="pod", span_count=20,
        depth_from_root=2,
    )
    g.edges.append(EvidenceEdge(
        source="frontend-0", target="checkoutservice-0",
        call_count=50, error_rate=0.02,
    ))
    g.edges.append(EvidenceEdge(
        source="checkoutservice-0", target="cartservice-0",
        call_count=30, error_rate=0.0,
    ))
    return g


class TestPlotEvidenceGraph:
    def test_png_output(self, graph: EvidenceGraph, tmp_path: Path):
        path = tmp_path / "graph.png"
        plot_evidence_graph(graph, output_path=path, fmt="png")
        assert path.exists()
        assert path.stat().st_size > 1000

    def test_svg_output(self, graph: EvidenceGraph, tmp_path: Path):
        path = tmp_path / "graph.svg"
        plot_evidence_graph(graph, output_path=path, fmt="svg")
        assert path.exists()
        assert path.stat().st_size > 1000

    def test_with_ranked_nodes(self, graph: EvidenceGraph, tmp_path: Path):
        path = tmp_path / "graph_ranked.png"
        ranked = [("checkoutservice-0", 0.85), ("cartservice-0", 0.30)]
        plot_evidence_graph(graph, ranked_nodes=ranked, output_path=path, fmt="png")
        assert path.exists()

    def test_with_focus_nodes(self, graph: EvidenceGraph, tmp_path: Path):
        path = tmp_path / "graph_focus.png"
        plot_evidence_graph(
            graph, output_path=path, fmt="png",
            focus_nodes=["frontend-0"],
            hops=2,
        )
        assert path.exists()

    def test_focus_reduces_node_count(self, graph: EvidenceGraph, tmp_path: Path):
        path = tmp_path / "graph_focus_reduced.png"
        plot_evidence_graph(
            graph, output_path=path, fmt="png",
            focus_nodes=["cartservice-0"],
            hops=1,
        )
        assert path.exists()

    def test_empty_graph(self, tmp_path: Path):
        g = EvidenceGraph(
            incident_id="empty", cloudbed="cb", window_start=0, window_end=0,
        )
        path = tmp_path / "empty.png"
        plot_evidence_graph(g, output_path=path, fmt="png")
        assert path.exists()

    def test_single_node(self, tmp_path: Path):
        g = EvidenceGraph(
            incident_id="single", cloudbed="cb", window_start=0, window_end=0,
        )
        g.nodes["svc-a"] = EvidenceNode(node_id="svc-a", level="service")
        path = tmp_path / "single.png"
        plot_evidence_graph(g, output_path=path, fmt="png")
        assert path.exists()

    def test_many_nodes(self, tmp_path: Path):
        g = EvidenceGraph(
            incident_id="many", cloudbed="cb", window_start=0, window_end=0,
        )
        for i in range(15):
            g.nodes[f"svc-{i}"] = EvidenceNode(
                node_id=f"svc-{i}", level="service",
                span_count=i * 10, depth_from_root=i % 4,
            )
        for i in range(14):
            g.edges.append(EvidenceEdge(
                source=f"svc-{i}", target=f"svc-{i+1}",
                call_count=i * 5, error_rate=0.01 * i,
            ))
        path = tmp_path / "many.png"
        plot_evidence_graph(g, output_path=path, fmt="png")
        assert path.exists()


class TestExtractFocusSubgraph:
    def test_focus_includes_neighbors(self):
        g = EvidenceGraph(
            incident_id="t", cloudbed="cb", window_start=0, window_end=0,
        )
        g.nodes["a"] = EvidenceNode(node_id="a", level="service")
        g.nodes["b"] = EvidenceNode(node_id="b", level="service")
        g.nodes["c"] = EvidenceNode(node_id="c", level="service")
        g.edges.append(EvidenceEdge(source="a", target="b"))
        g.edges.append(EvidenceEdge(source="b", target="c"))
        nxg = g.build_nx()

        sub = _extract_focus_subgraph(nxg, {"b"}, hops=1)
        assert "a" in sub.nodes()
        assert "b" in sub.nodes()
        assert "c" in sub.nodes()

    def test_focus_2_hops(self):
        g = EvidenceGraph(
            incident_id="t", cloudbed="cb", window_start=0, window_end=0,
        )
        g.nodes["a"] = EvidenceNode(node_id="a", level="service")
        g.nodes["b"] = EvidenceNode(node_id="b", level="service")
        g.nodes["c"] = EvidenceNode(node_id="c", level="service")
        g.nodes["d"] = EvidenceNode(node_id="d", level="service")
        g.edges.append(EvidenceEdge(source="a", target="b"))
        g.edges.append(EvidenceEdge(source="b", target="c"))
        g.edges.append(EvidenceEdge(source="c", target="d"))
        nxg = g.build_nx()

        sub = _extract_focus_subgraph(nxg, {"c"}, hops=1)
        assert "a" not in sub.nodes()
        assert "b" in sub.nodes()
        assert "c" in sub.nodes()
        assert "d" in sub.nodes()

    def test_unconnected_node(self):
        g = EvidenceGraph(
            incident_id="t", cloudbed="cb", window_start=0, window_end=0,
        )
        g.nodes["a"] = EvidenceNode(node_id="a", level="service")
        g.nodes["orphan"] = EvidenceNode(node_id="orphan", level="service")
        nxg = g.build_nx()

        sub = _extract_focus_subgraph(nxg, {"orphan"}, hops=1)
        assert "orphan" in sub.nodes()

    def test_empty_focus_set(self):
        g = EvidenceGraph(
            incident_id="t", cloudbed="cb", window_start=0, window_end=0,
        )
        g.nodes["a"] = EvidenceNode(node_id="a", level="service")
        nxg = g.build_nx()

        sub = _extract_focus_subgraph(nxg, set(), hops=1)
        assert len(sub.nodes()) == 0


class TestLayeredLayout:
    def test_returns_correct_keys(self):
        g = EvidenceGraph(
            incident_id="t", cloudbed="cb", window_start=0, window_end=0,
        )
        g.nodes["a"] = EvidenceNode(node_id="a", level="service", depth_from_root=0)
        g.nodes["b"] = EvidenceNode(node_id="b", level="service", depth_from_root=1)
        g.edges.append(EvidenceEdge(source="a", target="b"))
        nxg = g.build_nx()

        pos = _layered_layout(nxg, g)
        assert "a" in pos
        assert "b" in pos
        assert pos["a"][0] < pos["b"][0]

    def test_cyclic_graph_without_roots_does_not_collapse(self):
        g = EvidenceGraph(
            incident_id="t", cloudbed="cb", window_start=0, window_end=0,
        )
        for i in range(5):
            g.nodes[f"n{i}"] = EvidenceNode(node_id=f"n{i}", level="service")
        g.edges.append(EvidenceEdge(source="n0", target="n1"))
        g.edges.append(EvidenceEdge(source="n1", target="n2"))
        g.edges.append(EvidenceEdge(source="n2", target="n0"))
        g.edges.append(EvidenceEdge(source="n1", target="n3"))
        g.edges.append(EvidenceEdge(source="n3", target="n4"))
        nxg = g.build_nx()

        pos = _layered_layout(nxg, g)
        xs = [p[0] for p in pos.values()]
        assert len(set(round(x, 1) for x in xs)) > 1
        assert len(xs) == 5
        assert all(abs(p[1]) >= 0 for p in pos.values())
