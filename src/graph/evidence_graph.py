from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import networkx as nx
import numpy as np


@dataclass
class EvidenceNode:
    node_id: str
    cmdb_ids: list[str] = field(default_factory=list)
    level: str = "service"

    span_count: int = 0
    avg_duration_us: float = 0.0
    error_count: int = 0
    error_rate: float = 0.0
    operation_types: set[str] = field(default_factory=set)
    call_fan_out: int = 0
    call_fan_in: int = 0

    metric_features: dict[str, float] = field(default_factory=dict)

    log_total_count: int = 0
    log_error_count: int = 0
    log_warn_count: int = 0
    log_info_count: int = 0

    in_degree: int = 0
    out_degree: int = 0
    depth_from_root: int = 0
    is_leaf: bool = False
    is_root: bool = False

    is_root_cause: bool = False
    root_cause_reason: str | None = None
    root_cause_timestamp: int | None = None

    def __hash__(self) -> int:
        return hash(self.node_id)


@dataclass
class EvidenceEdge:
    source: str
    target: str
    call_count: int = 0
    avg_latency_us: float = 0.0
    error_count: int = 0
    error_rate: float = 0.0
    avg_duration_us: float = 0.0
    operation_name: str | None = None


@dataclass
class EvidenceGraph:
    incident_id: str
    cloudbed: str
    window_start: int
    window_end: int

    nodes: dict[str, EvidenceNode] = field(default_factory=dict)
    edges: list[EvidenceEdge] = field(default_factory=list)

    root_cause_nodes: list[str] = field(default_factory=list)
    trace_ids: set[str] = field(default_factory=set)

    _nx_graph: nx.DiGraph | None = None

    def build_nx(self) -> nx.DiGraph:
        if self._nx_graph is not None:
            return self._nx_graph
        g = nx.DiGraph()
        for node_id, node in self.nodes.items():
            attrs = {
                "level": node.level,
                "span_count": node.span_count,
                "is_root_cause": node.is_root_cause,
                "root_cause_reason": node.root_cause_reason or "",
            }
            g.add_node(node_id, **attrs)
        for edge in self.edges:
            attrs = {
                "call_count": edge.call_count,
                "avg_latency_us": edge.avg_latency_us,
                "error_rate": edge.error_rate,
                "operation_name": edge.operation_name or "",
            }
            g.add_edge(edge.source, edge.target, **attrs)
        self._nx_graph = g
        return g

    def summary(self) -> dict[str, Any]:
        return {
            "n_nodes": len(self.nodes),
            "n_edges": len(self.edges),
            "n_traces": len(self.trace_ids),
            "n_root_causes": len(self.root_cause_nodes),
            "incident_id": self.incident_id,
            "cloudbed": self.cloudbed,
        }
