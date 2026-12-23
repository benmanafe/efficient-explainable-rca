from __future__ import annotations

from pathlib import Path

import joblib
import networkx as nx

from src.graph.evidence_graph import EvidenceGraph


class GraphExporter:
    @staticmethod
    def to_graphml(graph: EvidenceGraph, path: str | Path) -> None:
        nx_graph = graph.build_nx()
        nx.write_graphml(nx_graph, str(path))

    @staticmethod
    def to_joblib(graph: EvidenceGraph, path: str | Path) -> None:
        joblib.dump(graph, str(path))

    @staticmethod
    def from_joblib(path: str | Path) -> EvidenceGraph:
        return joblib.load(str(path))
