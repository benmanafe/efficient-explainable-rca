import pytest

from src.data.types import Incident, IncidentLabel
from src.graph.evidence_graph import EvidenceGraph, EvidenceNode
from src.llm.parser import ResponseParser
from src.utils.time_utils import time_str_to_epoch


class TestParse:
    def test_valid_json(self):
        response = '{"component": "svc-a", "timestamp": "2022-03-20 09:09:06", "reason": "test"}'
        result = ResponseParser.parse(response)
        assert result["component"] == "svc-a"
        assert result["timestamp"] == "2022-03-20 09:09:06"
        assert result["reason"] == "test"

    def test_markdown_fence_stripped(self):
        response = '```json\n{"component": "svc-a"}\n```'
        result = ResponseParser.parse(response)
        assert result["component"] == "svc-a"

    def test_markdown_fence_no_lang(self):
        response = '```\n{"component": "svc-a"}\n```'
        result = ResponseParser.parse(response)
        assert result["component"] == "svc-a"

    def test_trailing_comma_fixed(self):
        response = '{"component": "svc-a", "reason": "test",}'
        result = ResponseParser.parse(response)
        assert result["component"] == "svc-a"
        assert result["reason"] == "test"

    def test_single_quotes_fixed(self):
        response = "{'component': 'svc-a', 'reason': 'test'}"
        result = ResponseParser.parse(response)
        assert result["component"] == "svc-a"
        assert result["reason"] == "test"

    def test_unquoted_keys_fixed(self):
        response = '{component: "svc-a", reason: "test"}'
        result = ResponseParser.parse(response)
        assert result["component"] == "svc-a"
        assert result["reason"] == "test"

    def test_empty_response_returns_defaults(self):
        result = ResponseParser.parse("")
        assert result["component"] == ""
        assert result["timestamp"] == ""
        assert result["reason"] == ""
        assert result["explanation"] == ""

    def test_gibberish_returns_defaults(self):
        result = ResponseParser.parse("this is not json at all")
        assert result["component"] == ""

    def test_partial_json_recovers_some(self):
        response = '{"component": "svc-a"}'
        result = ResponseParser.parse(response)
        assert result["component"] == "svc-a"
        assert result.get("reason") is None

    def test_extracts_json_from_text(self):
        response = "Here is my answer:\n\n{\"component\": \"svc-a\"}\n\nHope this helps."
        result = ResponseParser.parse(response)
        assert result["component"] == "svc-a"


class TestValidate:
    def test_valid_prediction(self):
        graph = EvidenceGraph(
            incident_id="t", cloudbed="cb",
            window_start=1647738000, window_end=1647739800,
        )
        graph.nodes["svc-a"] = EvidenceNode(node_id="svc-a")
        incident = Incident(
            incident_id="t", cloudbed="cb", date="2022-03-20",
            window_start=1647738000, window_end=1647739800,
            telemetry_start=1647738000, telemetry_end=1647739800,
            labels=[IncidentLabel(
                component="svc-a", reason="r",
                timestamp=1647738546, level="service",
            )],
        )
        parsed = {
            "component": "svc-a",
            "timestamp": "2022-03-20 09:09:06",
            "reason": "container CPU load",
        }
        errors = ResponseParser.validate(parsed, graph, incident)
        assert len(errors) == 0, errors

    def test_missing_component(self):
        parsed = {"component": "", "timestamp": "", "reason": ""}
        errors = ResponseParser.validate(parsed)
        assert any("component" in e for e in errors)

    def test_component_not_in_graph(self):
        graph = EvidenceGraph(
            incident_id="t", cloudbed="cb", window_start=0, window_end=100,
        )
        graph.nodes["svc-a"] = EvidenceNode(node_id="svc-a")
        parsed = {"component": "svc-z", "timestamp": "", "reason": "test"}
        errors = ResponseParser.validate(parsed, graph=graph)
        assert any("svc-z" in e for e in errors)

    def test_missing_reason(self):
        parsed = {"component": "svc-a", "timestamp": "", "reason": ""}
        errors = ResponseParser.validate(parsed)
        assert any("reason" in e for e in errors)

    def test_timestamp_outside_window(self):
        graph = EvidenceGraph(
            incident_id="t", cloudbed="cb", window_start=100, window_end=200,
        )
        incident = Incident(
            incident_id="t", cloudbed="cb", date="2022-03-20",
            window_start=100, window_end=200,
            telemetry_start=100, telemetry_end=200,
        )
        parsed = {
            "component": "svc-a",
            "timestamp": "2022-03-20 09:00:00",
            "reason": "test",
        }
        errors = ResponseParser.validate(parsed, graph, incident)
        assert any("outside" in e for e in errors)

    def test_invalid_timestamp_format(self):
        incident = Incident(
            incident_id="t", cloudbed="cb", date="2022-03-20",
            window_start=0, window_end=100000,
            telemetry_start=0, telemetry_end=100000,
        )
        parsed = {
            "component": "svc-a",
            "timestamp": "not a date",
            "reason": "test",
        }
        errors = ResponseParser.validate(parsed, incident=incident)
        assert any("valid datetime" in e for e in errors)
