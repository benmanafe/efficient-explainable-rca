from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.data.types import TaskType
from src.graph.evidence_graph import EvidenceGraph
from src.utils.time_utils import epoch_to_datetime

_SECTION_ORDER = [
    "incident_summary",
    "top_suspects",
    "service_dependency",
    "anomalous_metrics",
    "error_logs",
    "trace_anomalies",
    "topological_context",
]

_SECTION_LABELS = {
    "incident_summary": "=== INCIDENT SUMMARY ===\n",
    "top_suspects": "=== TOP SUSPECTS ===\n",
    "service_dependency": "=== SERVICE DEPENDENCY GRAPH ===\n",
    "anomalous_metrics": "=== ANOMALOUS METRICS ===\n",
    "error_logs": "=== ERROR LOGS ===\n",
    "trace_anomalies": "=== TRACE ANOMALIES ===\n",
    "topological_context": "=== TOPOLOGICAL CONTEXT ===\n",
}


class LLMContextBuilder:
    def __init__(
        self,
        token_budget: int = 8000,
        anomaly_z_threshold: float = 1.5,
    ):
        self._token_budget = token_budget
        self._anomaly_z_threshold = anomaly_z_threshold

    def build_context(
        self,
        graph: EvidenceGraph,
        ranked_nodes: list[tuple[str, float]] | None = None,
        task_type: TaskType | None = None,
        shap_data: dict[str, list[tuple[str, float]]] | None = None,
    ) -> tuple[str, int]:
        sections: dict[str, str] = {}

        sections["incident_summary"] = self._build_incident_summary(graph)
        sections["top_suspects"] = self._build_top_suspects(ranked_nodes, shap_data, graph)
        sections["service_dependency"] = self._build_service_dependency(graph)
        sections["anomalous_metrics"] = self._build_anomalous_metrics(graph, ranked_nodes)
        sections["error_logs"] = self._build_error_logs(graph, ranked_nodes)
        sections["trace_anomalies"] = self._build_trace_anomalies(graph)
        sections["topological_context"] = self._build_topological_context(graph, ranked_nodes)

        accumulated = ""
        for section_key in _SECTION_ORDER:
            content = sections.get(section_key, "")
            if not content:
                continue
            candidate = accumulated + content + "\n"
            if self._estimate_tokens(candidate) <= self._token_budget:
                accumulated = candidate
                continue
            if section_key == "incident_summary":
                accumulated = candidate
                continue
            # Section overflows the budget: keep as many of its leading lines
            # (strongest evidence first) as still fit, then stop.
            truncated = self._truncate_section(content, accumulated)
            if truncated:
                accumulated += truncated + "\n"
            break

        return accumulated.strip(), self._estimate_tokens(accumulated)

    def _truncate_section(self, content: str, accumulated: str) -> str:
        lines = content.rstrip("\n").split("\n")
        kept: list[str] = []
        for line in lines:
            trial = accumulated + "\n".join(kept + [line]) + "\n\n"
            if self._estimate_tokens(trial) > self._token_budget:
                break
            kept.append(line)
        # Need the header plus at least one body line to be useful.
        return "\n".join(kept) + "\n" if len(kept) >= 2 else ""

    @staticmethod
    def _build_incident_summary(graph: EvidenceGraph) -> str:
        lines = [
            f"Cloudbed: {graph.cloudbed}",
            f"Incident: {graph.incident_id}",
        ]
        if graph.window_start and graph.window_end:
            ts_start = epoch_to_datetime(graph.window_start)
            ts_end = epoch_to_datetime(graph.window_end)
            lines.append(f"Time Window: {ts_start} to {ts_end}")
        s = graph.summary()
        lines.append(f"Services: {s['n_nodes']} | Edges: {s['n_edges']} | Traces: {s['n_traces']}")
        return _SECTION_LABELS["incident_summary"] + "\n".join(lines) + "\n"

    @staticmethod
    def _build_top_suspects(
        ranked_nodes: list[tuple[str, float]] | None,
        shap_data: dict[str, list[tuple[str, float]]] | None = None,
        graph: EvidenceGraph | None = None,
    ) -> str:
        if not ranked_nodes:
            return ""
        lines = [_SECTION_LABELS["top_suspects"]]
        for rank, (node_id, prob) in enumerate(ranked_nodes[:5], start=1):
            entry = f"  {rank}. {node_id} (probability: {prob:.4f})"
            if shap_data and node_id in shap_data:
                contributions = shap_data[node_id][:3]
                evidence_parts = []
                for feat_name, shap_val in contributions:
                    sign = "+" if shap_val >= 0 else ""
                    evidence_parts.append(f"{feat_name} ({sign}{shap_val:.4f})")
                if evidence_parts:
                    entry += f"\n     Evidence: {', '.join(evidence_parts)}"
            if graph and node_id in graph.nodes:
                node = graph.nodes[node_id]
                hints = []
                if node.is_leaf:
                    hints.append("leaf service")
                if node.is_root:
                    hints.append("root service")
                if hints:
                    entry += f" ({', '.join(hints)})"
            lines.append(entry)
        return "\n".join(lines) + "\n"

    @staticmethod
    def _build_service_dependency(graph: EvidenceGraph) -> str:
        if not graph.edges:
            return ""
        lines = [_SECTION_LABELS["service_dependency"]]
        edges = sorted(
            graph.edges,
            key=lambda e: (e.error_rate, e.call_count),
            reverse=True,
        )
        for edge in edges[:20]:
            lat_ms = edge.avg_latency_us / 1000.0 if edge.avg_latency_us else 0.0
            err_pct = edge.error_rate * 100.0
            op = f" [{edge.operation_name}]" if edge.operation_name else ""
            lines.append(
                f"  {edge.source} \u2192 {edge.target}: {edge.call_count} calls, "
                f"{lat_ms:.2f}ms avg, {err_pct:.1f}% errors{op}"
            )
        if len(graph.edges) > 20:
            lines.append(f"  ... and {len(graph.edges) - 20} more edges")
        return "\n".join(lines) + "\n"

    def _build_anomalous_metrics(
        self,
        graph: EvidenceGraph,
        ranked_nodes: list[tuple[str, float]] | None,
    ) -> str:
        suspect_ids: set[str] = set()
        if ranked_nodes:
            suspect_ids = {nid for nid, _ in ranked_nodes[:5]}

        kpi_values: dict[str, list[float]] = {}
        for node in graph.nodes.values():
            for key, val in node.metric_features.items():
                kpi_values.setdefault(key, []).append(val)

        global_mean: dict[str, float] = {}
        global_std: dict[str, float] = {}
        for key, vals in kpi_values.items():
            arr = np.array(vals, dtype=np.float64)
            global_mean[key] = float(np.mean(arr))
            global_std[key] = float(np.std(arr, ddof=0)) if len(arr) > 1 else 0.0

        node_anomalies: dict[str, list[str]] = {}
        for node_id, node in graph.nodes.items():
            if suspect_ids and node_id not in suspect_ids:
                if len(node_anomalies) >= 3:
                    continue
            for key, val in node.metric_features.items():
                if global_std.get(key, 0) <= 1e-10:
                    continue
                z = abs(val - global_mean[key]) / global_std[key]
                if z > self._anomaly_z_threshold:
                    node_anomalies.setdefault(node_id, []).append(
                        f"    {key}: {val:.4f} (global mean={global_mean[key]:.4f}, "
                        f"z-score={z:.2f})"
                    )

        if not node_anomalies:
            return ""

        def _z(entry: str) -> float:
            return float(entry.rsplit("z-score=", 1)[1].rstrip(")"))

        ordered = {
            nid: sorted(items, key=_z, reverse=True)
            for nid, items in node_anomalies.items()
        }
        lines = [_SECTION_LABELS["anomalous_metrics"]]
        for node_id, anomalies in sorted(
            ordered.items(), key=lambda kv: _z(kv[1][0]), reverse=True,
        ):
            lines.append(f"  {node_id}:")
            lines.extend(anomalies)
        return "\n".join(lines) + "\n"

    @staticmethod
    def _build_error_logs(
        graph: EvidenceGraph,
        ranked_nodes: list[tuple[str, float]] | None,
    ) -> str:
        suspect_ids: set[str] = set()
        if ranked_nodes:
            suspect_ids = {nid for nid, _ in ranked_nodes[:5]}

        lines = [_SECTION_LABELS["error_logs"]]
        found = False
        for node_id, node in graph.nodes.items():
            if suspect_ids and node_id not in suspect_ids:
                continue
            if node.log_error_count > 0:
                lines.append(
                    f"  {node_id}: {node.log_error_count} errors, "
                    f"{node.log_warn_count} warnings, "
                    f"{node.log_total_count} total log entries"
                )
                found = True
        if not found:
            for node_id, node in graph.nodes.items():
                if node.log_total_count > 0:
                    lines.append(
                        f"  {node_id}: {node.log_total_count} total log entries "
                        f"(no errors)"
                    )
                    found = True
        if not found:
            return ""

        return "\n".join(lines) + "\n"

    @staticmethod
    def _build_trace_anomalies(graph: EvidenceGraph) -> str:
        high_error_edges = [
            e for e in graph.edges
            if e.error_rate > 0.05 and e.call_count > 0
        ]
        high_latency_nodes = [
            (nid, n) for nid, n in graph.nodes.items()
            if n.span_count > 0 and n.avg_duration_us > 500_000
        ]
        high_error_nodes = [
            (nid, n) for nid, n in graph.nodes.items()
            if n.span_count > 0 and n.error_rate > 0.1
        ]

        if not high_error_edges and not high_latency_nodes and not high_error_nodes:
            return ""

        lines = [_SECTION_LABELS["trace_anomalies"]]
        if high_error_edges:
            lines.append("  High-error edges (>5%):")
            for e in high_error_edges[:5]:
                lines.append(f"    {e.source} \u2192 {e.target}: {e.error_rate*100:.1f}% errors")
        if high_latency_nodes:
            lines.append("  High-latency services (>500ms):")
            for nid, n in high_latency_nodes[:5]:
                lines.append(f"    {nid}: {n.avg_duration_us/1000:.1f}ms avg")
        if high_error_nodes:
            lines.append("  High-error services (>10%):")
            for nid, n in high_error_nodes[:5]:
                lines.append(f"    {nid}: {n.error_rate*100:.1f}% error rate")
        return "\n".join(lines) + "\n"

    @staticmethod
    def _build_topological_context(
        graph: EvidenceGraph,
        ranked_nodes: list[tuple[str, float]] | None,
    ) -> str:
        suspect_ids: set[str] = set()
        if ranked_nodes:
            suspect_ids = {nid for nid, _ in ranked_nodes[:5]}
        else:
            suspect_ids = set(graph.nodes.keys())

        lines = [_SECTION_LABELS["topological_context"]]
        for node_id in suspect_ids:
            node = graph.nodes.get(node_id)
            if node is None:
                continue
            parts = [
                f"  {node_id}: depth={node.depth_from_root}, "
                f"fan-in={node.call_fan_in}, fan-out={node.call_fan_out}, "
                f"in-degree={node.in_degree}, out-degree={node.out_degree}"
            ]
            if node.is_root:
                parts[0] += ", ROOT"
            if node.is_leaf:
                parts[0] += ", LEAF"
            lines.append(parts[0])

        if len(lines) <= 1:
            return ""
        return "\n".join(lines) + "\n"

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        if not text:
            return 0
        return max(1, math.ceil(len(text) / 3.5))
