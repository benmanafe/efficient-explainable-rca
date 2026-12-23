from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data.types import Incident, IncidentLabel, TaskType
from src.graph.evidence_graph import EvidenceGraph, EvidenceNode, EvidenceEdge
from src.llm.context_builder import LLMContextBuilder
from src.llm.explainer import RCAExplainer
from src.llm.parser import ResponseParser
from src.ranking.ranker import EvidenceRanker
from src.utils.time_utils import time_str_to_epoch


def _make_incident(cloudbed: str = "cloudbed-1") -> Incident:
    return Incident(
        incident_id=f"{cloudbed}_2022-03-20_0900",
        cloudbed=cloudbed,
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


@pytest.fixture
def mock_explainer() -> MagicMock:
    m = MagicMock(spec=RCAExplainer)
    m.explain.return_value = {
        "incident_id": "cb1_2022-03-20_0900",
        "task_type": "task_7",
        "predicted_component": "svc-b",
        "predicted_timestamp": "2022-03-20 09:10:00",
        "predicted_reason": "container CPU load",
        "explanation": "svc-b had high CPU.",
        "ground_truth_components": ["svc-b"],
        "ground_truth_reasons": ["container CPU load"],
        "ground_truth_timestamps": [time_str_to_epoch("2022-03-20", "09:10")],
        "tokens_used": 500,
        "latency_ms": 100.0,
        "valid": True,
        "validation_errors": [],
    }
    return m


@pytest.fixture
def mock_graph_builder() -> MagicMock:
    m = MagicMock()
    g = EvidenceGraph(
        incident_id="cb1_2022-03-20_0900", cloudbed="cloudbed-1",
        window_start=time_str_to_epoch("2022-03-20", "09:00"),
        window_end=time_str_to_epoch("2022-03-20", "09:30"),
    )
    g.nodes["svc-a"] = EvidenceNode(node_id="svc-a", level="service")
    g.nodes["svc-b"] = EvidenceNode(node_id="svc-b", level="pod", is_root_cause=True)
    g.edges.append(EvidenceEdge(source="svc-a", target="svc-b"))
    m.build.return_value = g
    return m


@pytest.fixture
def mock_loader() -> MagicMock:
    from src.data.types import TelemetryWindow
    m = MagicMock()
    m.get_telemetry_window.return_value = TelemetryWindow(
        cloudbed="cloudbed-1", t_start=0, t_end=100,
        traces=[{"trace_id": "t1", "span_id": "s1", "cmdb_id": "svc-a"}],
        metrics_service=[{"service": "svc-a-grpc", "rr": "100"}],
    )
    return m


class TestExperimentRunner:
    def test_run_experiment_returns_dataframe(self, mock_graph_builder: MagicMock,
                                               mock_explainer: MagicMock,
                                               mock_loader: MagicMock):
        from src.experiments.configs import ExperimentConfig
        from src.experiments.runner import ExperimentRunner

        runner = ExperimentRunner(
            graph_builder=mock_graph_builder,
            ranker=None,
            explainer=mock_explainer,
            context_builder=LLMContextBuilder(token_budget=5000),
            loader=mock_loader,
        )
        cfg = ExperimentConfig(
            name="test_exp", use_graph=True, use_ranking=False, token_budget=5000,
        )
        incidents = [_make_incident()]
        df = runner.run_experiment(cfg, incidents)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1

    def test_dataframe_has_expected_columns(self, mock_graph_builder: MagicMock,
                                            mock_explainer: MagicMock,
                                            mock_loader: MagicMock):
        from src.experiments.configs import ExperimentConfig
        from src.experiments.runner import ExperimentRunner

        runner = ExperimentRunner(
            graph_builder=mock_graph_builder,
            ranker=None,
            explainer=mock_explainer,
            context_builder=LLMContextBuilder(token_budget=5000),
            loader=mock_loader,
        )
        df = runner.run_experiment(
            ExperimentConfig(name="test", use_graph=True, use_ranking=False, token_budget=5000),
            [_make_incident()],
        )
        expected = {"incident_id", "predicted_component", "predicted_reason",
                     "latency_ms", "valid", "context_snippet"}
        assert expected.issubset(set(df.columns))

    def test_run_all_returns_dict(self, mock_graph_builder: MagicMock,
                                  mock_explainer: MagicMock,
                                  mock_loader: MagicMock):
        from src.experiments.configs import EXPERIMENT_CONFIGS
        from src.experiments.runner import ExperimentRunner

        runner = ExperimentRunner(
            graph_builder=mock_graph_builder,
            ranker=None,
            explainer=mock_explainer,
            context_builder=LLMContextBuilder(token_budget=5000),
            loader=mock_loader,
        )
        incidents = [_make_incident()]
        results = runner.run_all(incidents, configs=EXPERIMENT_CONFIGS)
        assert isinstance(results, dict)
        assert len(results) == 5
        for name, df in results.items():
            assert isinstance(df, pd.DataFrame)

    def test_run_all_with_ranker(self, mock_graph_builder: MagicMock,
                                 mock_explainer: MagicMock,
                                 mock_loader: MagicMock):
        from src.experiments.configs import ExperimentConfig
        from src.experiments.runner import ExperimentRunner

        mock_ranker = MagicMock(spec=EvidenceRanker)
        mock_ranker.explain_predictions.return_value = {
            "ranked": [("svc-b", 0.85), ("svc-a", 0.30)],
            "shap_values": {"svc-b": [("cpu", 0.04)], "svc-a": [("mem", -0.02)]},
            "feature_names": ["cpu", "mem"],
        }

        runner = ExperimentRunner(
            graph_builder=mock_graph_builder,
            ranker=mock_ranker,
            explainer=mock_explainer,
            context_builder=LLMContextBuilder(token_budget=5000),
            loader=mock_loader,
        )
        cfg = ExperimentConfig(
            name="ranked_test", use_graph=True, use_ranking=True,
            token_budget=4000, top_k_for_context=5,
        )
        df = runner.run_experiment(cfg, [_make_incident()])
        assert len(df) == 1

    def test_context_snippet_included(self, mock_graph_builder: MagicMock,
                                      mock_explainer: MagicMock,
                                      mock_loader: MagicMock):
        from src.experiments.configs import ExperimentConfig
        from src.experiments.runner import ExperimentRunner

        runner = ExperimentRunner(
            graph_builder=mock_graph_builder,
            ranker=None,
            explainer=mock_explainer,
            context_builder=LLMContextBuilder(token_budget=5000),
            loader=mock_loader,
        )
        df = runner.run_experiment(
            ExperimentConfig(name="test", use_graph=True, use_ranking=False, token_budget=5000),
            [_make_incident()],
        )
        assert all(isinstance(s, str) for s in df["context_snippet"])

    def test_empty_incidents(self, mock_graph_builder: MagicMock,
                             mock_explainer: MagicMock,
                             mock_loader: MagicMock):
        from src.experiments.configs import ExperimentConfig
        from src.experiments.runner import ExperimentRunner

        runner = ExperimentRunner(
            graph_builder=mock_graph_builder,
            ranker=None,
            explainer=mock_explainer,
            context_builder=LLMContextBuilder(token_budget=5000),
            loader=mock_loader,
        )
        df = runner.run_experiment(
            ExperimentConfig(name="test", use_graph=True, use_ranking=False, token_budget=5000),
            [],
        )
        assert len(df) == 0

    def test_raw_context_experiment(self, mock_graph_builder: MagicMock,
                                    mock_explainer: MagicMock,
                                    mock_loader: MagicMock):
        from src.experiments.configs import ExperimentConfig
        from src.experiments.runner import ExperimentRunner

        runner = ExperimentRunner(
            graph_builder=mock_graph_builder,
            ranker=None,
            explainer=mock_explainer,
            context_builder=LLMContextBuilder(token_budget=5000),
            loader=mock_loader,
        )
        df = runner.run_experiment(
            ExperimentConfig(name="raw_test", use_graph=False, use_ranking=False, token_budget=5000),
            [_make_incident()],
        )
        assert len(df) == 1
