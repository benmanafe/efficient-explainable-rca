from pathlib import Path

from src.data.canonicalizer import ComponentCanonicalizer
from src.data.types import Incident, IncidentLabel, TelemetryWindow
from src.graph.builder import EvidenceGraphBuilder
from src.graph.evidence_graph import EvidenceGraph


FIXTURES = Path(__file__).parent / "fixtures"


def _make_builder() -> EvidenceGraphBuilder:
    return EvidenceGraphBuilder(ComponentCanonicalizer())


class TestEvidenceGraphBuilder:
    def test_build_from_single_trace(self):
        builder = _make_builder()
        incident = Incident(
            incident_id="test_incident",
            cloudbed="cloudbed-1",
            date="2022-03-20",
            window_start=100, window_end=200,
            telemetry_start=0, telemetry_end=300,
        )
        telemetry = TelemetryWindow(
            cloudbed="cloudbed-1", t_start=0, t_end=300,
            traces=[
                {"trace_id": "t1", "span_id": "s1", "cmdb_id": "svc-a",
                 "parent_span": "", "duration": "100", "status_code": "0",
                 "type": "rpc", "operation_name": "op1"},
                {"trace_id": "t1", "span_id": "s2", "cmdb_id": "svc-b",
                 "parent_span": "s1", "duration": "50", "status_code": "0",
                 "type": "rpc", "operation_name": "op2"},
            ],
        )
        graph = builder.build(incident, telemetry)
        assert isinstance(graph, EvidenceGraph)
        assert graph.incident_id == "test_incident"
        assert len(graph.nodes) == 2
        assert len(graph.edges) == 1
        assert graph.edges[0].source == "svc-a"
        assert graph.edges[0].target == "svc-b"

    def test_nodes_have_trace_features(self):
        builder = _make_builder()
        incident = Incident(
            incident_id="test", cloudbed="cloudbed-1", date="2022-03-20",
            window_start=0, window_end=100,
            telemetry_start=0, telemetry_end=200,
        )
        telemetry = TelemetryWindow(
            cloudbed="cloudbed-1", t_start=0, t_end=200,
            traces=[
                {"trace_id": "t1", "span_id": "s1", "cmdb_id": "svc-a",
                 "parent_span": "", "duration": "100", "status_code": "0",
                 "type": "rpc", "operation_name": "op1"},
                {"trace_id": "t1", "span_id": "s2", "cmdb_id": "svc-a",
                 "parent_span": "s1", "duration": "50", "status_code": "1",
                 "type": "db", "operation_name": "op2"},
            ],
        )
        graph = builder.build(incident, telemetry)
        node = graph.nodes["svc-a"]
        assert node.span_count == 2
        assert node.avg_duration_us == 75.0
        assert node.error_count == 1
        assert node.error_rate == 0.5
        assert "rpc" in node.operation_types
        assert "db" in node.operation_types

    def test_root_cause_nodes_labeled(self):
        builder = _make_builder()
        incident = Incident(
            incident_id="test", cloudbed="cloudbed-1", date="2022-03-20",
            window_start=0, window_end=100,
            telemetry_start=0, telemetry_end=200,
            labels=[IncidentLabel(
                component="svc-b", reason="test failure",
                timestamp=50, level="service",
            )],
        )
        telemetry = TelemetryWindow(
            cloudbed="cloudbed-1", t_start=0, t_end=200,
            traces=[
                {"trace_id": "t1", "span_id": "s1", "cmdb_id": "svc-a",
                 "parent_span": "", "duration": "10", "status_code": "0",
                 "type": "rpc", "operation_name": ""},
                {"trace_id": "t1", "span_id": "s2", "cmdb_id": "svc-b",
                 "parent_span": "s1", "duration": "20", "status_code": "0",
                 "type": "rpc", "operation_name": ""},
            ],
        )
        graph = builder.build(incident, telemetry)
        assert "svc-b" in graph.root_cause_nodes
        assert graph.nodes["svc-b"].is_root_cause is True
        assert graph.nodes["svc-b"].root_cause_reason == "test failure"
        assert graph.nodes["svc-a"].is_root_cause is False

    def test_metric_features_attached(self):
        builder = _make_builder()
        incident = Incident(
            incident_id="test", cloudbed="cloudbed-1", date="2022-03-20",
            window_start=0, window_end=100,
            telemetry_start=0, telemetry_end=200,
        )
        telemetry = TelemetryWindow(
            cloudbed="cloudbed-1", t_start=0, t_end=200,
            traces=[
                {"trace_id": "t1", "span_id": "s1", "cmdb_id": "svc-a",
                 "parent_span": "", "duration": "10", "status_code": "0",
                 "type": "rpc", "operation_name": ""},
            ],
            metrics_container=[
                {"cmdb_id": "svc-a", "kpi_name": "cpu_usage",
                 "timestamp": "50", "value": "0.5"},
            ],
        )
        graph = builder.build(incident, telemetry)
        assert "cpu_usage_mean" in graph.nodes["svc-a"].metric_features

    def test_log_features_attached(self):
        builder = _make_builder()
        incident = Incident(
            incident_id="test", cloudbed="cloudbed-1", date="2022-03-20",
            window_start=0, window_end=100,
            telemetry_start=0, telemetry_end=200,
        )
        telemetry = TelemetryWindow(
            cloudbed="cloudbed-1", t_start=0, t_end=200,
            traces=[
                {"trace_id": "t1", "span_id": "s1", "cmdb_id": "svc-a",
                 "parent_span": "", "duration": "10", "status_code": "0",
                 "type": "rpc", "operation_name": ""},
            ],
            logs_service=[
                {"cmdb_id": "svc-a", "value": "severity: error, message: fail"},
            ],
        )
        graph = builder.build(incident, telemetry)
        assert graph.nodes["svc-a"].log_error_count == 1

    def test_fan_in_out_computed(self):
        builder = _make_builder()
        incident = Incident(
            incident_id="test", cloudbed="cloudbed-1", date="2022-03-20",
            window_start=0, window_end=100,
            telemetry_start=0, telemetry_end=200,
        )
        telemetry = TelemetryWindow(
            cloudbed="cloudbed-1", t_start=0, t_end=200,
            traces=[
                {"trace_id": "t1", "span_id": "s1", "cmdb_id": "svc-a",
                 "parent_span": "", "duration": "10", "status_code": "0",
                 "type": "rpc", "operation_name": ""},
                {"trace_id": "t1", "span_id": "s2", "cmdb_id": "svc-b",
                 "parent_span": "s1", "duration": "10", "status_code": "0",
                 "type": "rpc", "operation_name": ""},
                {"trace_id": "t1", "span_id": "s3", "cmdb_id": "svc-c",
                 "parent_span": "s1", "duration": "10", "status_code": "0",
                 "type": "rpc", "operation_name": ""},
                {"trace_id": "t1", "span_id": "s4", "cmdb_id": "svc-c",
                 "parent_span": "s2", "duration": "10", "status_code": "0",
                 "type": "rpc", "operation_name": ""},
            ],
        )
        graph = builder.build(incident, telemetry)
        assert graph.nodes["svc-a"].call_fan_out == 2
        assert graph.nodes["svc-b"].call_fan_in == 1
        assert graph.nodes["svc-c"].call_fan_in == 2

    def test_empty_telemetry_no_traces(self):
        builder = _make_builder()
        incident = Incident(
            incident_id="test", cloudbed="cloudbed-1", date="2022-03-20",
            window_start=0, window_end=100,
            telemetry_start=0, telemetry_end=200,
            labels=[IncidentLabel(
                component="svc-a", reason="reason",
                timestamp=50, level="service",
            )],
        )
        telemetry = TelemetryWindow(
            cloudbed="cloudbed-1", t_start=0, t_end=200,
        )
        graph = builder.build(incident, telemetry)
        assert len(graph.nodes) == 0
        assert len(graph.edges) == 0
        assert len(graph.root_cause_nodes) == 0

    def test_summary_after_build(self):
        builder = _make_builder()
        incident = Incident(
            incident_id="test", cloudbed="cloudbed-1", date="2022-03-20",
            window_start=0, window_end=100,
            telemetry_start=0, telemetry_end=200,
        )
        telemetry = TelemetryWindow(
            cloudbed="cloudbed-1", t_start=0, t_end=200,
            traces=[
                {"trace_id": "t1", "span_id": "s1", "cmdb_id": "svc-a",
                 "parent_span": "", "duration": "10", "status_code": "0",
                 "type": "rpc", "operation_name": ""},
                {"trace_id": "t1", "span_id": "s2", "cmdb_id": "svc-b",
                 "parent_span": "s1", "duration": "10", "status_code": "0",
                 "type": "rpc", "operation_name": ""},
            ],
        )
        graph = builder.build(incident, telemetry)
        s = graph.summary()
        assert s["n_nodes"] == 2
        assert s["n_edges"] == 1


def test_service_level_label_marks_all_pods():
    from src.data.types import Incident, IncidentLabel
    from src.graph.builder import EvidenceGraphBuilder
    from src.graph.evidence_graph import EvidenceGraph, EvidenceNode

    graph = EvidenceGraph(incident_id="i", cloudbed="cloudbed-1", window_start=0, window_end=1)
    for n in ["cartservice-0", "cartservice-1", "cartservice2-0", "frontend-0"]:
        graph.nodes[n] = EvidenceNode(node_id=n)
    incident = Incident.__new__(Incident)
    incident.labels = [IncidentLabel(component="cartservice", reason="r", timestamp=1, level="service")]
    EvidenceGraphBuilder._attach_labels(graph, incident)
    assert sorted(graph.root_cause_nodes) == ["cartservice-0", "cartservice-1", "cartservice2-0"]
    assert not graph.nodes["frontend-0"].is_root_cause
