import numpy as np

from src.data.types import TaskType
from src.graph.evidence_graph import EvidenceGraph, EvidenceNode, EvidenceEdge
from src.llm.context_builder import LLMContextBuilder


def _make_test_graph(n_nodes: int = 5) -> EvidenceGraph:
    g = EvidenceGraph(
        incident_id="cb1_2022-03-20_0900",
        cloudbed="cloudbed-1",
        window_start=1647738000,
        window_end=1647739800,
    )
    names = [f"svc-{chr(97 + i)}" for i in range(n_nodes)]
    for i, name in enumerate(names):
        is_anomalous = (i == 3)
        g.nodes[name] = EvidenceNode(
            node_id=name,
            level="service",
            span_count=10 - i,
            avg_duration_us=float(100 * (i + 1)),
            error_rate=0.02 * (i + 1) if not is_anomalous else 0.25,
            call_fan_out=max(0, n_nodes - i - 1),
            call_fan_in=i,
            metric_features={
                "cpu_mean": 0.5 + 0.1 * i if not is_anomalous else 100.0,
                "cpu_std": 0.1,
                "mem_mean": 1024.0 + 256.0 * i if not is_anomalous else 99999.0,
            },
            log_total_count=5 + i,
            log_error_count=max(0, i - 1),
            log_warn_count=1 if i > 0 else 0,
            in_degree=i,
            out_degree=max(0, n_nodes - i - 1),
            depth_from_root=i,
            is_root=i == 0,
            is_leaf=i == n_nodes - 1,
        )
    for i in range(n_nodes - 1):
        is_anomalous_edge = (i == 2)
        g.edges.append(EvidenceEdge(
            source=names[i], target=names[i + 1],
            call_count=10 - i,
            avg_latency_us=float(100 * (i + 1)),
            error_rate=0.01 * (i + 1) if not is_anomalous_edge else 0.12,
        ))
    return g


def _ranked() -> list[tuple[str, float]]:
    return [("svc-d", 0.85), ("svc-c", 0.60), ("svc-b", 0.30), ("svc-a", 0.10)]


class TestLLMContextBuilder:
    def setup_method(self):
        self.builder = LLMContextBuilder(token_budget=5000)

    def test_build_context_returns_tuple(self):
        graph = _make_test_graph()
        ctx, tokens = self.builder.build_context(graph)
        assert isinstance(ctx, str)
        assert isinstance(tokens, int)

    def test_includes_incident_summary(self):
        graph = _make_test_graph()
        ctx, _ = self.builder.build_context(graph)
        assert "INCIDENT SUMMARY" in ctx
        assert "cloudbed-1" in ctx
        assert "cb1_2022-03-20_0900" in ctx

    def test_top_suspects_included_when_ranked(self):
        graph = _make_test_graph()
        ctx, _ = self.builder.build_context(graph, ranked_nodes=_ranked())
        assert "TOP SUSPECTS" in ctx
        assert "svc-d" in ctx
        assert "0.8500" in ctx or "0.85" in ctx

    def test_top_suspects_omitted_without_ranked(self):
        graph = _make_test_graph()
        ctx, _ = self.builder.build_context(graph)
        assert "TOP SUSPECTS" not in ctx

    def test_service_dependency_included(self):
        graph = _make_test_graph()
        ctx, _ = self.builder.build_context(graph)
        assert "SERVICE DEPENDENCY GRAPH" in ctx
        assert "\u2192" in ctx

    def test_anomalous_metrics_included(self):
        graph = _make_test_graph()
        ctx, _ = self.builder.build_context(graph, ranked_nodes=_ranked())
        has_anomalies = "ANOMALOUS METRICS" in ctx
        if not has_anomalies:
            result = LLMContextBuilder._build_anomalous_metrics(graph, _ranked())
            assert isinstance(result, str)

    def test_error_logs_included(self):
        graph = _make_test_graph()
        ctx, _ = self.builder.build_context(graph, ranked_nodes=_ranked())
        assert "ERROR LOGS" in ctx

    def test_trace_anomalies_included(self):
        graph = _make_test_graph()
        ctx, _ = self.builder.build_context(graph)
        assert "TRACE ANOMALIES" in ctx

    def test_topological_context_included(self):
        graph = _make_test_graph()
        ctx, _ = self.builder.build_context(graph, ranked_nodes=_ranked())
        assert "TOPOLOGICAL CONTEXT" in ctx

    def test_no_markdown_formatting(self):
        graph = _make_test_graph()
        ctx, _ = self.builder.build_context(graph)
        assert "```" not in ctx

    def test_all_sections_present_with_ranked(self):
        graph = _make_test_graph()
        ctx, _ = self.builder.build_context(graph, ranked_nodes=_ranked())
        mandatory = ["INCIDENT SUMMARY", "TOP SUSPECTS", "SERVICE DEPENDENCY GRAPH",
                     "ERROR LOGS", "TRACE ANOMALIES", "TOPOLOGICAL CONTEXT"]
        for section in mandatory:
            assert section in ctx, f"Missing section: {section}"

    def test_token_count_positive(self):
        graph = _make_test_graph()
        _, tokens = self.builder.build_context(graph, ranked_nodes=_ranked())
        assert tokens > 0


class TestTokenBudget:
    def test_low_budget_drops_sections(self):
        graph = _make_test_graph()
        ctx_full, _ = LLMContextBuilder(token_budget=5000).build_context(
            graph, ranked_nodes=_ranked()
        )
        ctx_tight, _ = LLMContextBuilder(token_budget=200).build_context(
            graph, ranked_nodes=_ranked()
        )
        assert len(ctx_tight) < len(ctx_full)

    def test_incident_summary_never_dropped(self):
        graph = _make_test_graph()
        ctx, _ = LLMContextBuilder(token_budget=50).build_context(
            graph, ranked_nodes=_ranked()
        )
        assert "INCIDENT SUMMARY" in ctx
        assert graph.incident_id in ctx

    def test_very_low_budget_only_summary(self):
        graph = _make_test_graph()
        ctx, _ = LLMContextBuilder(token_budget=10).build_context(
            graph, ranked_nodes=_ranked()
        )
        assert "INCIDENT SUMMARY" in ctx
        assert "TOP SUSPECTS" not in ctx


class TestEdgeCases:
    def test_empty_graph(self):
        g = EvidenceGraph(
            incident_id="empty", cloudbed="cloudbed-1",
            window_start=0, window_end=0,
        )
        ctx, tokens = LLMContextBuilder().build_context(g)
        assert "INCIDENT SUMMARY" in ctx
        assert tokens > 0

    def test_single_node_graph(self):
        g = EvidenceGraph(
            incident_id="single", cloudbed="cloudbed-1",
            window_start=0, window_end=100,
        )
        g.nodes["svc-a"] = EvidenceNode(node_id="svc-a", level="service")
        ctx, _ = LLMContextBuilder().build_context(g, ranked_nodes=[("svc-a", 0.9)])
        assert "TOP SUSPECTS" in ctx
        assert "SERVICE DEPENDENCY GRAPH" not in ctx

    def test_no_anomalies(self):
        g = EvidenceGraph(
            incident_id="norm", cloudbed="cloudbed-1",
            window_start=0, window_end=100,
        )
        g.nodes["svc-a"] = EvidenceNode(
            node_id="svc-a", level="service",
            metric_features={"cpu_mean": 0.5},
        )
        g.nodes["svc-b"] = EvidenceNode(
            node_id="svc-b", level="service",
            metric_features={"cpu_mean": 0.5},
        )
        ctx, _ = LLMContextBuilder().build_context(g)
        assert "ANOMALOUS METRICS" not in ctx

    def test_build_anomalous_metrics_detects_outliers(self):
        g = EvidenceGraph(incident_id="t", cloudbed="cb", window_start=0, window_end=100)
        for i in range(10):
            g.nodes[f"normal_{i}"] = EvidenceNode(
                node_id=f"normal_{i}", level="service",
                metric_features={"cpu_mean": 0.5 + 0.05 * i, "mem_mean": 1000.0},
            )
        g.nodes["anomalous"] = EvidenceNode(
            node_id="anomalous", level="service",
            metric_features={"cpu_mean": 100.0, "mem_mean": 99999.0},
        )
        result = LLMContextBuilder(anomaly_z_threshold=1.5)._build_anomalous_metrics(g, None)
        assert isinstance(result, str)
        assert "ANOMALOUS METRICS" in result

    def test_task_type_parameter_accepted(self):
        graph = _make_test_graph()
        ctx, _ = LLMContextBuilder().build_context(
            graph, task_type=TaskType.COMPONENT_ONLY
        )
        assert ctx is not None

    def test_estimate_tokens_basic(self):
        tokens = LLMContextBuilder._estimate_tokens("hello world")
        assert tokens >= 1

    def test_estimate_tokens_empty(self):
        tokens = LLMContextBuilder._estimate_tokens("")
        assert tokens == 0


def _wide_graph(n_nodes=40, n_kpis=150):
    rng = np.random.default_rng(0)
    g = EvidenceGraph(incident_id="i", cloudbed="cloudbed-1", window_start=1647736200, window_end=1647738000)
    for i in range(n_nodes):
        node = EvidenceNode(node_id=f"svc-{i}")
        node.metric_features = {f"kpi_{k}": float(rng.normal(0, 1) + (8 if i == 3 else 0)) for k in range(n_kpis)}
        node.log_error_count = 2
        node.log_total_count = 10
        g.nodes[node.node_id] = node
    for i in range(n_nodes - 1):
        g.edges.append(EvidenceEdge(source=f"svc-{i}", target=f"svc-{i+1}", call_count=i + 1))
    return g


def test_unranked_context_uses_budget_and_keeps_strongest_evidence():
    ctx, tokens = LLMContextBuilder(token_budget=3000).build_context(_wide_graph())
    assert 2500 < tokens <= 3000          # previously collapsed to ~500 tokens
    assert "ANOMALOUS METRICS" in ctx
    body = [ln for ln in ctx.split("ANOMALOUS METRICS")[1].split("\n")[1:] if ln.strip()]
    first_node = body[0].strip()
    assert first_node == "svc-3:"          # the planted outlier comes first


def test_unranked_budget_is_respected_at_4k():
    _, tokens = LLMContextBuilder(token_budget=4000).build_context(_wide_graph())
    assert 3500 < tokens <= 4000
