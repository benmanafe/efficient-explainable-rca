from __future__ import annotations

import re
from typing import Any

from src.data.canonicalizer import ComponentCanonicalizer
from src.graph.evidence_graph import EvidenceNode

_SEVERITY_PATTERN = re.compile(r"severity:\s*(\w+)", re.IGNORECASE)


class LogAttacher:
    def __init__(self, canonicalizer: ComponentCanonicalizer):
        self._canonicalizer = canonicalizer

    def attach(
        self,
        nodes: dict[str, EvidenceNode],
        logs_proxy: list[dict[str, Any]],
        logs_service: list[dict[str, Any]],
    ) -> None:
        self._attach_logs(nodes, logs_proxy, is_proxy=True)
        self._attach_logs(nodes, logs_service, is_proxy=False)

    def _attach_logs(
        self,
        nodes: dict[str, EvidenceNode],
        logs: list[dict[str, Any]],
        is_proxy: bool,
    ) -> None:
        node_logs: dict[str, list[dict[str, Any]]] = {}
        for row in logs:
            raw_cmdb = row.get("cmdb_id", "")
            canonical = self._canonicalizer.canonicalize(raw_cmdb)
            if canonical not in nodes:
                continue
            node_logs.setdefault(canonical, []).append(row)

        for node_id, node in nodes.items():
            entries = node_logs.get(node_id, [])
            if is_proxy:
                node.log_total_count += len(entries)
                node.log_info_count += len(entries)
            else:
                for entry in entries:
                    severity = self._parse_severity(str(entry.get("value", "")))
                    node.log_total_count += 1
                    if severity == "error":
                        node.log_error_count += 1
                    elif severity == "warn":
                        node.log_warn_count += 1
                    else:
                        node.log_info_count += 1

    @staticmethod
    def _parse_severity(value: str) -> str:
        match = _SEVERITY_PATTERN.search(value)
        if match:
            return match.group(1).lower()
        return "info"
