from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from src.config import Config
from src.graph.evidence_graph import EvidenceGraph


class FeatureExtractor:
    def __init__(self, config: Config | None = None):
        self._config = config
    TRACE_FEATURES = [
        "span_count", "avg_duration_us", "error_rate",
        "call_fan_out", "call_fan_in", "operation_type_count",
    ]

    LOG_FEATURES = [
        "log_error_ratio", "log_warn_ratio", "log_density",
    ]

    TOPOLOGY_FEATURES = [
        "in_degree", "out_degree", "depth_from_root",
        "is_leaf", "is_root",
    ]

    LEVEL_FEATURES = [
        "level_pod", "level_node", "level_service",
    ]

    def get_feature_names(self) -> list[str]:
        return (
            self.TRACE_FEATURES
            + ["<metric_keys>"]
            + self.LOG_FEATURES
            + self.TOPOLOGY_FEATURES
            + self.LEVEL_FEATURES
        )

    def compute_topological(self, graph: EvidenceGraph) -> None:
        adjacency: dict[str, list[str]] = {nid: [] for nid in graph.nodes}
        reverse_adj: dict[str, list[str]] = {nid: [] for nid in graph.nodes}
        for edge in graph.edges:
            if edge.source in adjacency and edge.target in adjacency:
                adjacency[edge.source].append(edge.target)
                reverse_adj[edge.target].append(edge.source)

        in_degree = {nid: len(reverse_adj[nid]) for nid in graph.nodes}
        out_degree = {nid: len(adjacency[nid]) for nid in graph.nodes}

        for node_id, node in graph.nodes.items():
            node.in_degree = in_degree[node_id]
            node.out_degree = out_degree[node_id]

        roots = [
            nid for nid in graph.nodes
            if in_degree[nid] == 0 and out_degree[nid] > 0
        ]
        if not roots:
            roots = [nid for nid in graph.nodes if in_degree[nid] == 0]
        if not roots:
            roots = list(graph.nodes.keys())[:1]

        depth: dict[str, int] = {nid: 0 for nid in graph.nodes}

        for root in roots:
            visited: set[str] = set()
            queue: deque[tuple[str, int]] = deque()
            queue.append((root, 0))
            visited.add(root)
            while queue:
                current, d = queue.popleft()
                if d > depth[current]:
                    depth[current] = d
                for neighbor in adjacency.get(current, []):
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append((neighbor, d + 1))

        for node_id, node in graph.nodes.items():
            node.depth_from_root = depth[node_id]
            node.is_leaf = out_degree[node_id] == 0 and in_degree[node_id] > 0
            node.is_root = in_degree[node_id] == 0 and out_degree[node_id] > 0

    def extract_node_features(
        self, graph: EvidenceGraph,
    ) -> tuple[np.ndarray, list[str], list[str]]:
        self.compute_topological(graph)

        all_metric_keys: list[str] = sorted({
            k for node in graph.nodes.values()
            for k in node.metric_features
        })

        feature_names = (
            self.TRACE_FEATURES
            + all_metric_keys
            + self.LOG_FEATURES
            + self.TOPOLOGY_FEATURES
            + self.LEVEL_FEATURES
        )

        node_ids: list[str] = []
        rows: list[list[float]] = []

        for node_id, node in graph.nodes.items():
            node_ids.append(node_id)
            row: list[float] = []

            row.extend([
                float(node.span_count),
                float(node.avg_duration_us),
                float(node.error_rate),
                float(node.call_fan_out),
                float(node.call_fan_in),
                float(len(node.operation_types)),
            ])

            for key in all_metric_keys:
                row.append(float(node.metric_features.get(key, 0.0)))

            log_err_ratio = 0.0
            log_warn_ratio = 0.0
            log_density = 0.0
            if node.log_total_count > 0:
                window_minutes = max(
                    (graph.window_end - graph.window_start) / 60.0, 1.0
                )
                log_err_ratio = node.log_error_count / node.log_total_count
                log_warn_ratio = node.log_warn_count / node.log_total_count
                log_density = node.log_total_count / window_minutes
            row.extend([log_err_ratio, log_warn_ratio, log_density])

            row.extend([
                float(node.in_degree),
                float(node.out_degree),
                float(node.depth_from_root),
                float(1.0 if node.is_leaf else 0.0),
                float(1.0 if node.is_root else 0.0),
            ])

            row.extend([
                float(1.0 if node.level == "pod" else 0.0),
                float(1.0 if node.level == "node" else 0.0),
                float(1.0 if node.level == "service" else 0.0),
            ])

            rows.append(row)

        matrix = np.array(rows, dtype=np.float64)
        return matrix, node_ids, feature_names

    def extract_edge_features(
        self, graph: EvidenceGraph,
    ) -> tuple[np.ndarray, list[tuple[str, str]], list[str]]:
        feature_names = [
            "call_count", "avg_latency_us", "error_count",
            "error_rate", "avg_duration_us",
        ]
        edge_keys: list[tuple[str, str]] = []
        rows: list[list[float]] = []

        for edge in graph.edges:
            edge_keys.append((edge.source, edge.target))
            rows.append([
                float(edge.call_count),
                float(edge.avg_latency_us),
                float(edge.error_count),
                float(edge.error_rate),
                float(edge.avg_duration_us),
            ])

        matrix = np.array(rows, dtype=np.float64) if rows else np.empty(
            (0, len(feature_names)), dtype=np.float64
        )
        return matrix, edge_keys, feature_names
