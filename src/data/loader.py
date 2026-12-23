from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl

from src.data.types import Incident, TelemetryWindow
from src.utils.time_utils import get_date_folder
from src.utils.io_utils import get_telemetry_path, verify_file


_METRIC_TYPES = {"container", "mesh", "node", "runtime", "service"}
_LOG_TYPES = {"proxy", "service"}

_METRIC_FILE_NAMES = {
    "container": "metric_container.csv",
    "mesh": "metric_mesh.csv",
    "node": "metric_node.csv",
    "runtime": "metric_runtime.csv",
    "service": "metric_service.csv",
}

_LOG_FILE_NAMES = {
    "proxy": "log_proxy.csv",
    "service": "log_service.csv",
}

_TRACE_FILE_NAME = "trace_span.csv"


class TelemetryLoader:
    def __init__(self, dataset_root: str | Path):
        self._root = Path(dataset_root)

    def load_traces(
        self, cloudbed: str, t_start: int, t_end: int
    ) -> list[dict[str, Any]]:
        date_folder = get_date_folder(t_start)
        path = get_telemetry_path(self._root, cloudbed, date_folder, "trace", _TRACE_FILE_NAME)
        if not verify_file(path):
            return []
        return self._stream_filter(path, "timestamp", t_start, t_end, is_ms=True)

    def load_metrics(
        self, cloudbed: str, metric_type: str, t_start: int, t_end: int
    ) -> list[dict[str, Any]]:
        if metric_type not in _METRIC_TYPES:
            raise ValueError(f"Unknown metric type: {metric_type}. Choose from {_METRIC_TYPES}")
        date_folder = get_date_folder(t_start)
        file_name = _METRIC_FILE_NAMES[metric_type]
        path = get_telemetry_path(self._root, cloudbed, date_folder, "metric", file_name)
        if not verify_file(path):
            return []
        return self._stream_filter(path, "timestamp", t_start, t_end, is_ms=False)

    def load_logs(
        self, cloudbed: str, log_type: str, t_start: int, t_end: int
    ) -> list[dict[str, Any]]:
        if log_type not in _LOG_TYPES:
            raise ValueError(f"Unknown log type: {log_type}. Choose from {_LOG_TYPES}")
        date_folder = get_date_folder(t_start)
        file_name = _LOG_FILE_NAMES[log_type]
        path = get_telemetry_path(self._root, cloudbed, date_folder, "log", file_name)
        if not verify_file(path):
            return []
        return self._stream_filter(path, "timestamp", t_start, t_end, is_ms=False)

    def get_telemetry_window(self, incident: Incident) -> TelemetryWindow:
        cloudbed = incident.cloudbed
        t_start = incident.telemetry_start
        t_end = incident.telemetry_end

        traces = self.load_traces(cloudbed, t_start, t_end)
        metrics_container = self.load_metrics(cloudbed, "container", t_start, t_end)
        metrics_node = self.load_metrics(cloudbed, "node", t_start, t_end)
        metrics_service = self.load_metrics(cloudbed, "service", t_start, t_end)
        metrics_runtime = self.load_metrics(cloudbed, "runtime", t_start, t_end)
        metrics_mesh = self.load_metrics(cloudbed, "mesh", t_start, t_end)
        logs_proxy = self.load_logs(cloudbed, "proxy", t_start, t_end)
        logs_service = self.load_logs(cloudbed, "service", t_start, t_end)

        return TelemetryWindow(
            cloudbed=cloudbed,
            t_start=t_start,
            t_end=t_end,
            traces=traces,
            metrics_container=metrics_container,
            metrics_node=metrics_node,
            metrics_service=metrics_service,
            metrics_runtime=metrics_runtime,
            metrics_mesh=metrics_mesh,
            logs_proxy=logs_proxy,
            logs_service=logs_service,
        )

    def _stream_filter(
        self,
        path: Path,
        ts_col: str,
        t_start: int,
        t_end: int,
        is_ms: bool = False,
    ) -> list[dict[str, Any]]:
        if is_ms:
            filter_start = t_start * 1000
            filter_end = t_end * 1000
        else:
            filter_start = t_start
            filter_end = t_end

        try:
            result = (
                pl.scan_csv(str(path), infer_schema_length=0)
                .with_columns(pl.col(ts_col).cast(pl.Int64))
                .filter(pl.col(ts_col) >= filter_start)
                .filter(pl.col(ts_col) < filter_end)
                .collect(engine="streaming")
            )
        except Exception:
            return []

        dicts = result.to_dicts()
        if is_ms:
            for d in dicts:
                d[ts_col] = d[ts_col] // 1000
        return dicts
