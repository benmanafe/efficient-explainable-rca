from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.data.canonicalizer import ComponentCanonicalizer
from src.graph.evidence_graph import EvidenceNode


class MetricAttacher:
    def __init__(self, canonicalizer: ComponentCanonicalizer):
        self._canonicalizer = canonicalizer

    def attach(
        self,
        nodes: dict[str, EvidenceNode],
        metrics_container: list[dict[str, Any]],
        metrics_node: list[dict[str, Any]],
        metrics_service: list[dict[str, Any]],
        metrics_runtime: list[dict[str, Any]],
        metrics_mesh: list[dict[str, Any]],
    ) -> None:
        self._attach_standard(nodes, metrics_container)
        self._attach_standard(nodes, metrics_node)
        self._attach_standard(nodes, metrics_runtime)
        self._attach_standard(nodes, metrics_mesh)
        self._attach_service_metrics(nodes, metrics_service)

    def _attach_standard(
        self,
        nodes: dict[str, EvidenceNode],
        rows: list[dict[str, Any]],
    ) -> None:
        node_series: dict[str, dict[str, list[tuple[int, float]]]] = {}
        for row in rows:
            raw_cmdb = row.get("cmdb_id", "")
            canonical = self._canonicalizer.canonicalize(raw_cmdb)
            if canonical not in nodes:
                continue
            kpi = row.get("kpi_name", "")
            ts = int(row.get("timestamp", 0))
            try:
                val = float(row.get("value", 0))
            except (ValueError, TypeError):
                continue
            if kpi:
                node_series.setdefault(canonical, {}).setdefault(kpi, []).append((ts, val))

        for node_id, node in nodes.items():
            series = node_series.get(node_id, {})
            for kpi_name, values in series.items():
                aggregated = self._aggregate(values)
                for key, val in aggregated.items():
                    node.metric_features[f"{kpi_name}_{key}"] = val

    def _attach_service_metrics(
        self,
        nodes: dict[str, EvidenceNode],
        rows: list[dict[str, Any]],
    ) -> None:
        node_series: dict[str, dict[str, list[tuple[int, float]]]] = {}
        for row in rows:
            service_name = row.get("service", "")
            canonical = self._canonicalizer.canonicalize(service_name)
            if canonical not in nodes:
                continue
            ts = int(row.get("timestamp", 0))
            for col in ("rr", "sr", "mrt", "count"):
                try:
                    val = float(row.get(col, 0))
                except (ValueError, TypeError):
                    continue
                node_series.setdefault(canonical, {}).setdefault(col, []).append((ts, val))

        for node_id, node in nodes.items():
            series = node_series.get(node_id, {})
            for kpi_name, values in series.items():
                aggregated = self._aggregate(values)
                for key, val in aggregated.items():
                    node.metric_features[f"service_{kpi_name}_{key}"] = val

    @staticmethod
    def _aggregate(
        series: list[tuple[int, float]]
    ) -> dict[str, float]:
        if not series:
            return {}
        values = [v for _, v in series]
        arr = np.array(values, dtype=np.float64)
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr, ddof=0))
        trend = MetricAttacher._compute_trend(series)
        changepoint = MetricAttacher._compute_changepoint(values)
        spectral_entropy = MetricAttacher._compute_spectral_entropy(values)
        autocorr = MetricAttacher._compute_autocorr_lag1(values)
        peak_to_mean = MetricAttacher._compute_peak_to_mean_ratio(values)
        return {
            "mean": mean_val,
            "std": std_val,
            "trend": trend,
            "changepoint": changepoint,
            "spectral_entropy": spectral_entropy,
            "autocorr_lag1": autocorr,
            "peak_to_mean": peak_to_mean,
        }

    @staticmethod
    def _compute_trend(series: list[tuple[int, float]]) -> float:
        if len(series) < 2:
            return 0.0
        timestamps = np.array([t for t, _ in series], dtype=np.float64)
        values = np.array([v for _, v in series], dtype=np.float64)
        with np.errstate(all="ignore"):
            coeffs = np.polyfit(timestamps, values, 1)
        return float(coeffs[0]) if not np.isnan(coeffs[0]) else 0.0

    @staticmethod
    def _compute_changepoint(values: list[float]) -> float:
        arr = np.array(values, dtype=np.float64)
        n = len(arr)
        if n < 4:
            return 0.0
        total_var = float(np.var(arr, ddof=0))
        if total_var < 1e-12:
            return 0.0
        best_reduction = 0.0
        for split in range(1, n - 1):
            left = arr[:split]
            right = arr[split:]
            left_var = float(np.var(left, ddof=0)) * len(left)
            right_var = float(np.var(right, ddof=0)) * len(right)
            reduction = total_var * n - (left_var + right_var)
            if reduction > best_reduction:
                best_reduction = reduction
        return round(best_reduction / (total_var * n + 1e-12), 6)

    @staticmethod
    def _compute_spectral_entropy(values: list[float]) -> float:
        arr = np.array(values, dtype=np.float64)
        n = len(arr)
        if n < 3:
            return 0.0
        fft = np.fft.fft(arr - float(np.mean(arr)))
        psd = np.abs(fft[:n // 2]) ** 2
        psd_sum = float(np.sum(psd))
        if psd_sum < 1e-12:
            return 0.0
        psd_norm = psd / psd_sum
        entropy = -float(np.sum(psd_norm * np.log2(psd_norm + 1e-12)))
        max_entropy = math.log2(n // 2) if n // 2 > 0 else 1.0
        return round(entropy / max_entropy, 6) if max_entropy > 0 else 0.0

    @staticmethod
    def _compute_autocorr_lag1(values: list[float]) -> float:
        arr = np.array(values, dtype=np.float64)
        n = len(arr)
        if n < 3:
            return 0.0
        with np.errstate(all="ignore"):
            corr = np.corrcoef(arr[:-1], arr[1:])
        if np.isnan(corr[0, 1]):
            return 1.0
        return round(float(corr[0, 1]), 6)

    @staticmethod
    def _compute_peak_to_mean_ratio(values: list[float]) -> float:
        arr = np.array(values, dtype=np.float64)
        mean_val = float(np.mean(arr))
        if abs(mean_val) < 1e-12:
            return 0.0
        return round(float(np.max(arr)) / mean_val, 6)
