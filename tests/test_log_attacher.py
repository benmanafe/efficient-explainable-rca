import pytest
from src.data.canonicalizer import ComponentCanonicalizer
from src.graph.evidence_graph import EvidenceNode
from src.graph.log_attacher import LogAttacher


def _make_attacher() -> LogAttacher:
    return LogAttacher(ComponentCanonicalizer())


def _node(nid: str) -> EvidenceNode:
    return EvidenceNode(node_id=nid)


class TestLogAttacher:
    def test_severity_counts(self):
        nodes = {"svc-a": _node("svc-a")}
        logs_service = [
            {"cmdb_id": "svc-a", "value": "severity: info, message: OK"},
            {"cmdb_id": "svc-a", "value": "severity: warn, message: Slow"},
            {"cmdb_id": "svc-a", "value": "severity: error, message: Failed"},
            {"cmdb_id": "svc-a", "value": "severity: error, message: Timeout"},
            {"cmdb_id": "svc-a", "value": "severity: info, message: Done"},
        ]
        attacher = _make_attacher()
        attacher.attach(nodes, logs_proxy=[], logs_service=logs_service)
        node = nodes["svc-a"]
        assert node.log_total_count == 5
        assert node.log_error_count == 2
        assert node.log_warn_count == 1
        assert node.log_info_count == 2

    def test_unknown_severity_counts_as_info(self):
        nodes = {"svc-a": _node("svc-a")}
        logs_service = [
            {"cmdb_id": "svc-a", "value": "severity: unknown, message: Test"},
            {"cmdb_id": "svc-a", "value": "random message with no severity"},
        ]
        attacher = _make_attacher()
        attacher.attach(nodes, logs_proxy=[], logs_service=logs_service)
        node = nodes["svc-a"]
        assert node.log_total_count == 2
        assert node.log_info_count == 2
        assert node.log_error_count == 0

    def test_proxy_logs_count_as_info(self):
        nodes = {"envoy-1": _node("envoy-1")}
        logs_proxy = [
            {"cmdb_id": "envoy-1", "value": "POST /api HTTP/1.1 200"},
            {"cmdb_id": "envoy-1", "value": "POST /api HTTP/1.1 503"},
        ]
        attacher = _make_attacher()
        attacher.attach(nodes, logs_proxy=logs_proxy, logs_service=[])
        node = nodes["envoy-1"]
        assert node.log_total_count == 2
        assert node.log_info_count == 2

    def test_no_logs_for_node(self):
        nodes = {"svc-a": _node("svc-a"), "svc-b": _node("svc-b")}
        logs_service = [
            {"cmdb_id": "svc-a", "value": "severity: info, message: OK"},
        ]
        attacher = _make_attacher()
        attacher.attach(nodes, logs_proxy=[], logs_service=logs_service)
        assert nodes["svc-a"].log_total_count == 1
        assert nodes["svc-b"].log_total_count == 0

    def test_canonicalized_cmdb_id_matched(self):
        nodes = {"adservice-0": _node("adservice-0")}
        logs_service = [
            {"cmdb_id": "node-1.adservice-0", "value": "severity: error, message: Fail"},
        ]
        attacher = _make_attacher()
        attacher.attach(nodes, logs_proxy=[], logs_service=logs_service)
        assert nodes["adservice-0"].log_total_count == 1
        assert nodes["adservice-0"].log_error_count == 1

    def test_parse_severity(self):
        assert LogAttacher._parse_severity("severity: error, message: x") == "error"
        assert LogAttacher._parse_severity("severity: warn, message: x") == "warn"
        assert LogAttacher._parse_severity("severity: Info, message: x") == "info"
        assert LogAttacher._parse_severity("no severity here") == "info"
