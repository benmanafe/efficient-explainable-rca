from __future__ import annotations

from typing import Any

from src.data.canonicalizer import ComponentCanonicalizer


def _parse_status_code(raw: str | int) -> int:
    try:
        return int(raw)
    except (ValueError, TypeError):
        return 0 if str(raw).lower() in ("ok", "0", "") else 1
from src.data.types import Incident, TelemetryWindow
from src.graph.evidence_graph import EvidenceGraph, EvidenceNode
from src.graph.feature_extractor import FeatureExtractor
from src.graph.trace_graph import TraceGraphBuilder
from src.graph.metric_attacher import MetricAttacher
from src.graph.log_attacher import LogAttacher
from src.utils.matching import component_matches


class EvidenceGraphBuilder:
    def __init__(self, canonicalizer: ComponentCanonicalizer):
        self._canonicalizer = canonicalizer
        self._trace_builder = TraceGraphBuilder(canonicalizer)
        self._metric_attacher = MetricAttacher(canonicalizer)
        self._log_attacher = LogAttacher(canonicalizer)
        self._feature_extractor = FeatureExtractor()

    def build(
        self,
        incident: Incident,
        telemetry: TelemetryWindow,
    ) -> EvidenceGraph:
        edges, component_names = self._trace_builder.build(telemetry.traces)

        graph = EvidenceGraph(
            incident_id=incident.incident_id,
            cloudbed=incident.cloudbed,
            window_start=incident.window_start,
            window_end=incident.window_end,
        )

        self._create_nodes(graph, component_names, telemetry.traces)
        graph.edges = edges

        self._attach_trace_features(graph, telemetry.traces)
        self._compute_fan_in_out(graph)

        self._metric_attacher.attach(
            graph.nodes,
            telemetry.metrics_container,
            telemetry.metrics_node,
            telemetry.metrics_service,
            telemetry.metrics_runtime,
            telemetry.metrics_mesh,
        )

        self._log_attacher.attach(
            graph.nodes,
            telemetry.logs_proxy,
            telemetry.logs_service,
        )

        self._attach_labels(graph, incident)

        self._compute_basic_topology(graph)

        self._feature_extractor.compute_topological(graph)

        graph.trace_ids = self._extract_trace_ids(telemetry.traces)

        return graph

    def _create_nodes(
        self,
        graph: EvidenceGraph,
        component_names: set[str],
        spans: list[dict[str, Any]],
    ) -> None:
        seen_ids: set[str] = set()
        for span in spans:
            raw = span.get("cmdb_id", "")
            canonical = self._canonicalizer.canonicalize(raw)
            if canonical not in seen_ids:
                seen_ids.add(canonical)
                level = self._canonicalizer.get_level(canonical)
                graph.nodes[canonical] = EvidenceNode(
                    node_id=canonical,
                    cmdb_ids=[raw],
                    level=level,
                )
            else:
                existing = graph.nodes[canonical]
                if raw not in existing.cmdb_ids:
                    existing.cmdb_ids.append(raw)

        for name in component_names:
            if name not in graph.nodes:
                level = self._canonicalizer.get_level(name)
                graph.nodes[name] = EvidenceNode(
                    node_id=name,
                    level=level,
                )

    def _attach_trace_features(
        self,
        graph: EvidenceGraph,
        spans: list[dict[str, Any]],
    ) -> None:
        node_spans: dict[str, list[dict[str, Any]]] = {}
        for span in spans:
            raw = span.get("cmdb_id", "")
            canonical = self._canonicalizer.canonicalize(raw)
            if canonical in graph.nodes:
                node_spans.setdefault(canonical, []).append(span)

        for node_id, node in graph.nodes.items():
            node_spans_for_node = node_spans.get(node_id, [])
            node.span_count = len(node_spans_for_node)
            if node.span_count > 0:
                durations = [int(s.get("duration", 0)) for s in node_spans_for_node]
                node.avg_duration_us = sum(durations) / node.span_count
                errs = sum(
                    1 for s in node_spans_for_node
                    if _parse_status_code(s.get("status_code", 1)) != 0
                )
                node.error_count = errs
                node.error_rate = errs / node.span_count
                op_types = set(s.get("type", "") for s in node_spans_for_node if s.get("type"))
                node.operation_types = op_types

    @staticmethod
    def _compute_fan_in_out(graph: EvidenceGraph) -> None:
        for node_id in graph.nodes:
            graph.nodes[node_id].call_fan_in = 0
            graph.nodes[node_id].call_fan_out = 0

        for edge in graph.edges:
            if edge.source in graph.nodes:
                graph.nodes[edge.source].call_fan_out += 1
            if edge.target in graph.nodes:
                graph.nodes[edge.target].call_fan_in += 1

    @staticmethod
    def _attach_labels(
        graph: EvidenceGraph,
        incident: Incident,
    ) -> None:
        for label in incident.labels:
            # A service-level label marks every pod of that service; pod- and
            # host-level labels only mark an exact node.
            for node_id in graph.nodes:
                if not component_matches(node_id, label.component):
                    continue
                graph.nodes[node_id].is_root_cause = True
                graph.nodes[node_id].root_cause_reason = label.reason
                graph.nodes[node_id].root_cause_timestamp = label.timestamp
                if node_id not in graph.root_cause_nodes:
                    graph.root_cause_nodes.append(node_id)

    @staticmethod
    def _compute_basic_topology(graph: EvidenceGraph) -> None:
        for node_id, node in graph.nodes.items():
            node.in_degree = sum(1 for e in graph.edges if e.target == node_id)
            node.out_degree = sum(1 for e in graph.edges if e.source == node_id)
            node.is_root = node.in_degree == 0 and node.out_degree > 0
            node.is_leaf = node.out_degree == 0 and node.in_degree > 0

    @staticmethod
    def _extract_trace_ids(spans: list[dict[str, Any]]) -> set[str]:
        return set(s.get("trace_id", "") for s in spans if s.get("trace_id"))
