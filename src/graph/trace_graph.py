from __future__ import annotations

from typing import Any

from src.data.canonicalizer import ComponentCanonicalizer
from src.graph.evidence_graph import EvidenceEdge


class TraceGraphBuilder:
    def __init__(self, canonicalizer: ComponentCanonicalizer):
        self._canonicalizer = canonicalizer

    def build(
        self, spans: list[dict[str, Any]]
    ) -> tuple[list[EvidenceEdge], set[str]]:
        traces: dict[str, list[dict[str, Any]]] = {}
        for span in spans:
            tid = span.get("trace_id", "")
            if tid:
                traces.setdefault(tid, []).append(span)

        raw_edges: list[dict[str, Any]] = []
        component_names: set[str] = set()

        for tid, trace_spans in traces.items():
            span_map: dict[str, dict[str, Any]] = {}
            for s in trace_spans:
                sid = s.get("span_id", "")
                if sid:
                    span_map[sid] = s

            for span in trace_spans:
                child_raw = span.get("cmdb_id", "")
                child_cmdb = self._canonicalizer.canonicalize(child_raw)
                component_names.add(child_cmdb)

                parent_id = span.get("parent_span", "")
                if not parent_id:
                    continue

                parent_span = span_map.get(parent_id)
                if parent_span is None:
                    continue

                parent_raw = parent_span.get("cmdb_id", "")
                parent_cmdb = self._canonicalizer.canonicalize(parent_raw)
                component_names.add(parent_cmdb)

                duration = int(span.get("duration", 0))
                raw_status = span.get("status_code", 1)
                try:
                    status = int(raw_status)
                except (ValueError, TypeError):
                    status = 0 if str(raw_status).lower() in ("ok", "0", "") else 1

                raw_edges.append({
                    "source": parent_cmdb,
                    "target": child_cmdb,
                    "duration": duration,
                    "status": status,
                })

        edges = self._aggregate_edges(raw_edges)
        return edges, component_names

    @staticmethod
    def _aggregate_edges(
        raw_edges: list[dict[str, Any]]
    ) -> list[EvidenceEdge]:
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for e in raw_edges:
            key = (e["source"], e["target"])
            groups.setdefault(key, []).append(e)

        aggregated: list[EvidenceEdge] = []
        for (source, target), group in groups.items():
            total_calls = len(group)
            total_duration = sum(g["duration"] for g in group)
            error_count = sum(1 for g in group if g["status"] != 0)
            avg_duration = total_duration / total_calls if total_calls > 0 else 0.0
            error_rate = error_count / total_calls if total_calls > 0 else 0.0

            aggregated.append(EvidenceEdge(
                source=source,
                target=target,
                call_count=total_calls,
                avg_latency_us=avg_duration,
                avg_duration_us=avg_duration,
                error_count=error_count,
                error_rate=error_rate,
                operation_name=None,
            ))

        return aggregated
