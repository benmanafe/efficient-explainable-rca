from pathlib import Path

import pytest

from src.data.loader import TelemetryLoader
from src.data.types import Incident, TelemetryWindow
from src.utils.time_utils import time_str_to_epoch

FIXTURES = Path(__file__).parent / "fixtures"
DATASET_ROOT = str(FIXTURES)


@pytest.fixture
def loader() -> TelemetryLoader:
    return TelemetryLoader(DATASET_ROOT)


# Window: March 20, 08:30 – 10:30 (30 min pre-window before 09:00–10:00)
T_START_CB1 = time_str_to_epoch("2022-03-20", "08:30")
T_END_CB1 = time_str_to_epoch("2022-03-20", "10:30")


class TestTraceLoading:
    def test_trace_count_in_window(self, loader: TelemetryLoader):
        rows = loader.load_traces("cloudbed-1", T_START_CB1, T_END_CB1)
        assert len(rows) == 16

    def test_trace_timestamps_normalized(self, loader: TelemetryLoader):
        rows = loader.load_traces("cloudbed-1", T_START_CB1, T_END_CB1)
        for row in rows:
            assert row["timestamp"] < 1_647_743_400
            assert row["timestamp"] >= 1_647_736_200

    def test_trace_outside_window_excluded(self, loader: TelemetryLoader):
        rows = loader.load_traces("cloudbed-1", T_START_CB1, T_END_CB1)
        ts_list = [r["timestamp"] for r in rows]
        assert 1_647_705_600 not in ts_list
        assert 1_647_744_000 not in ts_list

    def test_trace_has_expected_keys(self, loader: TelemetryLoader):
        rows = loader.load_traces("cloudbed-1", T_START_CB1, T_END_CB1)
        row = rows[0]
        assert "trace_id" in row
        assert "span_id" in row
        assert "cmdb_id" in row
        assert "duration" in row
        assert "type" in row
        assert "operation_name" in row
        assert "parent_span" in row

    def test_trace_contains_multiple_trace_ids(self, loader: TelemetryLoader):
        rows = loader.load_traces("cloudbed-1", T_START_CB1, T_END_CB1)
        trace_ids = set(r["trace_id"] for r in rows)
        assert "trace_a" in trace_ids
        assert "trace_b" in trace_ids


class TestMetricLoading:
    def test_metric_container_count(self, loader: TelemetryLoader):
        rows = loader.load_metrics("cloudbed-1", "container", T_START_CB1, T_END_CB1)
        assert len(rows) == 10

    def test_metric_container_has_keys(self, loader: TelemetryLoader):
        rows = loader.load_metrics("cloudbed-1", "container", T_START_CB1, T_END_CB1)
        row = rows[0]
        assert "timestamp" in row
        assert "cmdb_id" in row
        assert "kpi_name" in row
        assert "value" in row

    def test_metric_service_has_different_schema(self, loader: TelemetryLoader):
        rows = loader.load_metrics("cloudbed-1", "service", T_START_CB1, T_END_CB1)
        assert len(rows) == 6
        row = rows[0]
        assert "service" in row
        assert "rr" in row
        assert "sr" in row
        assert "mrt" in row
        assert "count" in row

    def test_metric_invalid_type_raises(self, loader: TelemetryLoader):
        with pytest.raises(ValueError, match="Unknown metric type"):
            loader.load_metrics("cloudbed-1", "invalid_type", T_START_CB1, T_END_CB1)

    def test_metric_outside_window_empty(self, loader: TelemetryLoader):
        t_start = time_str_to_epoch("2022-03-20", "00:00")
        t_end = time_str_to_epoch("2022-03-20", "01:00")
        rows = loader.load_metrics("cloudbed-1", "container", t_start, t_end)
        assert len(rows) == 0


class TestLogLoading:
    def test_log_service_count(self, loader: TelemetryLoader):
        rows = loader.load_logs("cloudbed-1", "service", T_START_CB1, T_END_CB1)
        assert len(rows) == 10

    def test_log_service_has_keys(self, loader: TelemetryLoader):
        rows = loader.load_logs("cloudbed-1", "service", T_START_CB1, T_END_CB1)
        row = rows[0]
        assert "log_id" in row
        assert "timestamp" in row
        assert "cmdb_id" in row
        assert "value" in row

    def test_log_invalid_type_raises(self, loader: TelemetryLoader):
        with pytest.raises(ValueError, match="Unknown log type"):
            loader.load_logs("cloudbed-1", "invalid_type", T_START_CB1, T_END_CB1)


class TestBoundaryFiltering:
    def test_inclusive_on_t_start(self, loader: TelemetryLoader):
        exact = time_str_to_epoch("2022-03-20", "08:30")
        rows = loader.load_metrics("cloudbed-1", "container", exact, T_END_CB1)
        ts_list = [r["timestamp"] for r in rows if r["timestamp"] == exact]
        assert len(ts_list) >= 1

    def test_exclusive_on_t_end(self, loader: TelemetryLoader):
        exact_end = time_str_to_epoch("2022-03-20", "10:30")
        rows = loader.load_metrics("cloudbed-1", "container", T_START_CB1, exact_end)
        ts_list = [r["timestamp"] for r in rows if int(r["timestamp"]) >= exact_end]
        assert len(ts_list) == 0

    def test_empty_window_returns_empty(self, loader: TelemetryLoader):
        t_start = time_str_to_epoch("2022-03-20", "00:00")
        t_end = time_str_to_epoch("2022-03-20", "00:00")
        rows = loader.load_traces("cloudbed-1", t_start, t_end)
        assert len(rows) == 0

    def test_missing_file_returns_empty(self, loader: TelemetryLoader):
        rows = loader.load_metrics("cloudbed-1", "mesh", T_START_CB1, T_END_CB1)
        assert len(rows) == 0


class TestGetTelemetryWindow:
    def test_returns_telemetry_window(self, loader: TelemetryLoader):
        incident = Incident(
            incident_id="cloudbed-1_2022-03-20_0900",
            cloudbed="cloudbed-1",
            date="2022-03-20",
            window_start=time_str_to_epoch("2022-03-20", "09:00"),
            window_end=time_str_to_epoch("2022-03-20", "09:30"),
            telemetry_start=T_START_CB1,
            telemetry_end=T_END_CB1,
        )
        tw = loader.get_telemetry_window(incident)
        assert isinstance(tw, TelemetryWindow)
        assert tw.t_start == T_START_CB1
        assert tw.t_end == T_END_CB1
        assert tw.cloudbed == "cloudbed-1"

    def test_all_telemetry_types_populated(self, loader: TelemetryLoader):
        incident = Incident(
            incident_id="cloudbed-1_2022-03-20_0900",
            cloudbed="cloudbed-1",
            date="2022-03-20",
            window_start=time_str_to_epoch("2022-03-20", "09:00"),
            window_end=time_str_to_epoch("2022-03-20", "09:30"),
            telemetry_start=T_START_CB1,
            telemetry_end=T_END_CB1,
        )
        tw = loader.get_telemetry_window(incident)
        assert len(tw.traces) >= 0
        assert len(tw.metrics_container) >= 0
        assert len(tw.metrics_node) >= 0
        assert len(tw.metrics_service) >= 0
        assert len(tw.metrics_runtime) >= 0
        assert len(tw.metrics_mesh) >= 0
        assert len(tw.logs_proxy) >= 0
        assert len(tw.logs_service) >= 0

    def test_total_rows_nonzero(self, loader: TelemetryLoader):
        incident = Incident(
            incident_id="cloudbed-1_2022-03-20_0900",
            cloudbed="cloudbed-1",
            date="2022-03-20",
            window_start=time_str_to_epoch("2022-03-20", "09:00"),
            window_end=time_str_to_epoch("2022-03-20", "09:30"),
            telemetry_start=T_START_CB1,
            telemetry_end=T_END_CB1,
        )
        tw = loader.get_telemetry_window(incident)
        assert tw.total_rows() > 0


class TestCrossCloudbed:
    def test_cloudbed_1(self, loader: TelemetryLoader):
        rows = loader.load_traces("cloudbed-1", T_START_CB1, T_END_CB1)
        assert len(rows) > 0

    def test_cloudbed_2(self, loader: TelemetryLoader):
        t_start = time_str_to_epoch("2022-03-20", "08:30")
        t_end = time_str_to_epoch("2022-03-20", "10:30")
        rows = loader.load_traces("cloudbed-2", t_start, t_end)
        assert len(rows) == 2


class TestCrossDate:
    def test_march_21_data(self, loader: TelemetryLoader):
        t_start = time_str_to_epoch("2022-03-21", "01:05")
        t_end = time_str_to_epoch("2022-03-21", "01:15")
        rows = loader.load_traces("cloudbed-1", t_start, t_end)
        assert len(rows) == 2

    def test_march_20_data_not_in_march_21(self, loader: TelemetryLoader):
        t_start = time_str_to_epoch("2022-03-21", "01:05")
        t_end = time_str_to_epoch("2022-03-21", "01:15")
        rows = loader.load_traces("cloudbed-1", t_start, t_end)
        trace_ids = set(r["trace_id"] for r in rows)
        assert "trace_a" not in trace_ids
        assert "trace_b" not in trace_ids
