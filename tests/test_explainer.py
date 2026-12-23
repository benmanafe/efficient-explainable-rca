from unittest.mock import MagicMock

import pytest

from src.data.types import Incident, IncidentLabel, TaskType
from src.graph.evidence_graph import EvidenceGraph, EvidenceNode, EvidenceEdge
from src.llm.context_builder import LLMContextBuilder
from src.llm.explainer import RCAExplainer
from src.llm.inference import LLMClient
from src.llm.parser import ResponseParser


@pytest.fixture
def mock_llm() -> LLMClient:
    mock = MagicMock(spec=LLMClient)
    mock.complete.return_value = (
        '{"component": "svc-b", "timestamp": "2022-03-20 09:10:00", '
        '"reason": "container CPU load", "explanation": "svc-b had high CPU."}'
    )
    return mock


@pytest.fixture
def graph() -> EvidenceGraph:
    g = EvidenceGraph(
        incident_id="cb1_2022-03-20_0900", cloudbed="cloudbed-1",
        window_start=time_str_to_epoch("2022-03-20", "09:00"),
        window_end=time_str_to_epoch("2022-03-20", "09:30"),
    )
    g.nodes["svc-a"] = EvidenceNode(
        node_id="svc-a", level="service", span_count=10,
    )
    g.nodes["svc-b"] = EvidenceNode(
        node_id="svc-b", level="pod", span_count=5, is_root_cause=True,
    )
    g.edges.append(EvidenceEdge(source="svc-a", target="svc-b"))
    return g


@pytest.fixture
def incident() -> Incident:
    return Incident(
        incident_id="cb1_2022-03-20_0900", cloudbed="cloudbed-1",
        date="2022-03-20",
        window_start=time_str_to_epoch("2022-03-20", "09:00"),
        window_end=time_str_to_epoch("2022-03-20", "09:30"),
        telemetry_start=time_str_to_epoch("2022-03-20", "08:30"),
        telemetry_end=time_str_to_epoch("2022-03-20", "09:30"),
        task_types=[TaskType.ALL_THREE],
        labels=[IncidentLabel(
            component="svc-b", reason="container CPU load",
            timestamp=time_str_to_epoch("2022-03-20", "09:10"),
            level="pod",
        )],
    )


from src.utils.time_utils import time_str_to_epoch, datetime_to_epoch, epoch_to_datetime


class TestRCAExplainer:
    def test_explain_returns_dict(self, mock_llm: LLMClient, graph: EvidenceGraph,
                                   incident: Incident):
        explainer = RCAExplainer(
            context_builder=LLMContextBuilder(token_budget=5000),
            llm=mock_llm,
            parser=ResponseParser(),
        )
        result = explainer.explain(graph, ranked_nodes=None, incident=incident)
        assert isinstance(result, dict)
        assert result["incident_id"] == "cb1_2022-03-20_0900"
        assert result["task_type"] == "task_7"

    def test_explain_contains_prediction(self, mock_llm: LLMClient,
                                         graph: EvidenceGraph, incident: Incident):
        explainer = RCAExplainer(
            context_builder=LLMContextBuilder(token_budget=5000),
            llm=mock_llm,
            parser=ResponseParser(),
        )
        result = explainer.explain(graph, ranked_nodes=None, incident=incident)
        assert result["predicted_component"] == "svc-b"
        assert result["predicted_timestamp"] == "2022-03-20 09:10:00"
        assert result["predicted_reason"] == "container CPU load"

    def test_explain_contains_ground_truth(self, mock_llm: LLMClient,
                                           graph: EvidenceGraph, incident: Incident):
        explainer = RCAExplainer(
            context_builder=LLMContextBuilder(token_budget=5000),
            llm=mock_llm,
            parser=ResponseParser(),
        )
        result = explainer.explain(graph, ranked_nodes=None, incident=incident)
        assert "svc-b" in result["ground_truth_components"]
        assert "container CPU load" in result["ground_truth_reasons"]

    def test_explain_contains_metadata(self, mock_llm: LLMClient,
                                       graph: EvidenceGraph, incident: Incident):
        explainer = RCAExplainer(
            context_builder=LLMContextBuilder(token_budget=5000),
            llm=mock_llm,
            parser=ResponseParser(),
        )
        result = explainer.explain(graph, ranked_nodes=None, incident=incident)
        assert "tokens_used" in result
        assert result["tokens_used"] > 0
        assert "latency_ms" in result
        assert result["latency_ms"] >= 0
        assert "valid" in result

    def test_explain_with_ranked_nodes(self, mock_llm: LLMClient,
                                       graph: EvidenceGraph, incident: Incident):
        explainer = RCAExplainer(
            context_builder=LLMContextBuilder(token_budget=5000),
            llm=mock_llm,
            parser=ResponseParser(),
        )
        ranked = [("svc-b", 0.85), ("svc-a", 0.30)]
        result = explainer.explain(graph, ranked_nodes=ranked, incident=incident)
        assert result["predicted_component"] == "svc-b"

    def test_explain_with_original_instruction(self, mock_llm: LLMClient,
                                               graph: EvidenceGraph,
                                               incident: Incident):
        explainer = RCAExplainer(
            context_builder=LLMContextBuilder(token_budget=5000),
            llm=mock_llm,
            parser=ResponseParser(),
        )
        result = explainer.explain(
            graph, ranked_nodes=None, incident=incident,
            original_instruction="Find the failing component",
        )
        assert result is not None

    def test_explain_valid_true_when_match(self, mock_llm: LLMClient,
                                           graph: EvidenceGraph, incident: Incident):
        explainer = RCAExplainer(
            context_builder=LLMContextBuilder(token_budget=5000),
            llm=mock_llm,
            parser=ResponseParser(),
        )
        result = explainer.explain(graph, ranked_nodes=None, incident=incident)
        assert result["valid"] is True

    def test_explain_valid_false_on_mismatch(self, graph: EvidenceGraph,
                                             incident: Incident):
        mock = MagicMock(spec=LLMClient)
        mock.complete.return_value = '{"component": "svc-z", "reason": "x", "timestamp": "2022-03-20 09:00:01"}'
        explainer = RCAExplainer(
            context_builder=LLMContextBuilder(token_budget=5000),
            llm=mock,
            parser=ResponseParser(),
        )
        result = explainer.explain(graph, ranked_nodes=None, incident=incident)
        assert result["valid"] is False
        assert len(result["validation_errors"]) > 0

    def test_llm_called_with_context(self, mock_llm: LLMClient,
                                     graph: EvidenceGraph, incident: Incident):
        explainer = RCAExplainer(
            context_builder=LLMContextBuilder(token_budget=5000),
            llm=mock_llm,
            parser=ResponseParser(),
        )
        explainer.explain(graph, ranked_nodes=None, incident=incident)
        assert mock_llm.complete.called
        call_args = mock_llm.complete.call_args
        assert len(call_args[0]) >= 2
        assert isinstance(call_args[0][0], str)
        assert isinstance(call_args[0][1], str)
