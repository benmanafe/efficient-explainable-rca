from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from tqdm import tqdm

from src.config import Config
from src.data.loader import TelemetryLoader
from src.data.types import Incident, TelemetryWindow
from src.experiments.configs import ExperimentConfig
from src.graph.builder import EvidenceGraphBuilder
from src.llm.context_builder import LLMContextBuilder
from src.llm.explainer import RCAExplainer
from src.ranking.ranker import EvidenceRanker
from src.utils.io_utils import get_telemetry_path, verify_file

logger = logging.getLogger(__name__)


class ExperimentRunner:
    def __init__(
        self,
        graph_builder: EvidenceGraphBuilder,
        ranker: EvidenceRanker | None,
        explainer: RCAExplainer,
        context_builder: LLMContextBuilder,
        loader: TelemetryLoader,
        config: Config | None = None,
    ):
        self._graph_builder = graph_builder
        self._ranker = ranker
        self._explainer = explainer
        self._context_builder = context_builder
        self._loader = loader
        self._config = config

    def run_all(
        self,
        incidents: list[Incident],
        configs: list[ExperimentConfig] | None = None,
    ) -> dict[str, pd.DataFrame]:
        from src.experiments.configs import EXPERIMENT_CONFIGS

        configs = configs or EXPERIMENT_CONFIGS
        results: dict[str, pd.DataFrame] = {}
        for cfg in configs:
            logger.info("Running experiment: %s", cfg.name)
            results[cfg.name] = self.run_experiment(cfg, incidents)
        return results

    def run_experiment(
        self,
        config: ExperimentConfig,
        incidents: list[Incident],
    ) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []

        for inc in tqdm(incidents, desc=config.name, unit="incident"):
            if not inc.trace_available:
                continue

            try:
                telemetry = self._loader.get_telemetry_window(inc)
                graph = self._graph_builder.build(inc, telemetry)

                ranked_nodes: list[tuple[str, float]] | None = None
                shap_data: dict[str, list[tuple[str, float]]] | None = None
                if config.use_ranking and self._ranker is not None:
                    if config.use_shap:
                        expl_result = self._ranker.explain_predictions(graph, top_k=5)
                        ranked_nodes = expl_result.get("ranked")
                        shap_data = expl_result.get("shap_values")
                    else:
                        ranked_nodes = self._ranker.top_k(graph, config.top_k_for_context)

                if config.use_graph:
                    explanation_context, _ = self._context_builder.build_context(
                        graph, ranked_nodes=ranked_nodes, shap_data=shap_data,
                    )
                else:
                    explanation_context = self._build_raw_context(telemetry, config.token_budget)

                result = self._explainer.explain(
                    graph,
                    ranked_nodes=ranked_nodes,
                    incident=inc,
                    original_instruction=(
                        inc.original_instructions[0] if inc.original_instructions else None
                    ),
                    shap_data=shap_data,
                    context_override=None if config.use_graph else explanation_context,
                )
                result["context_snippet"] = explanation_context[:200]
            except Exception as e:
                logger.error("Failed to process incident %s: %s", inc.incident_id, e)
                result = {
                    "incident_id": inc.incident_id,
                    "task_type": inc.task_types[0].value if inc.task_types else "",
                    "predicted_component": "",
                    "predicted_timestamp": "",
                    "predicted_reason": "",
                    "explanation": "",
                    "ground_truth_components": [l.component for l in inc.labels],
                    "ground_truth_reasons": [l.reason for l in inc.labels],
                    "ground_truth_timestamps": [l.timestamp for l in inc.labels],
                    "tokens_used": 0,
                    "latency_ms": 0.0,
                    "valid": False,
                    "validation_errors": [str(e)],
                    "context_snippet": "",
                }
            rows.append(result)

        return pd.DataFrame(rows)

    @staticmethod
    def _build_raw_context_balanced(
        telemetry: TelemetryWindow,
        token_budget: int,
    ) -> str:
        """Raw-telemetry baseline that covers every component.

        Takes a fixed number of evenly spaced raw rows per component (sorted by
        time, then KPI). No labels, anomaly scores, graph structure or ranking
        are used, so the context stays raw; it only avoids showing one component.
        """
        import numpy as np

        def pick(rows: list[dict], key: str, per_group: int, sort_keys: tuple[str, ...]):
            groups: dict[str, list[dict]] = {}
            for r in rows:
                groups.setdefault(str(r.get(key, "")), []).append(r)
            out: list[dict] = []
            for name in sorted(groups):
                g = sorted(groups[name], key=lambda r: tuple(str(r.get(k, "")) for k in sort_keys))
                idx = np.unique(np.linspace(0, len(g) - 1, min(per_group, len(g))).astype(int))
                out.extend(g[i] for i in idx)
            return out

        parts = [
            f"Cloudbed: {telemetry.cloudbed}",
            f"Time Window: {telemetry.t_start} to {telemetry.t_end}",
        ]
        sections = [
            ("Service Metrics", telemetry.metrics_service, "service", 3, ("timestamp",),
             lambda m: f"  [{m.get('timestamp','')}] {m.get('service','')}: rr={m.get('rr','')}, "
                       f"sr={m.get('sr','')}, mrt={m.get('mrt','')}ms, count={m.get('count','')}"),
            ("Container Metrics", telemetry.metrics_container, "cmdb_id", 3, ("timestamp", "kpi_name"),
             lambda m: f"  [{m.get('timestamp','')}] {m.get('cmdb_id','')}: {m.get('kpi_name','')} = {m.get('value','')}"),
            ("Node Metrics", telemetry.metrics_node, "cmdb_id", 3, ("timestamp", "kpi_name"),
             lambda m: f"  [{m.get('timestamp','')}] {m.get('cmdb_id','')}: {m.get('kpi_name','')} = {m.get('value','')}"),
            ("Runtime Metrics", telemetry.metrics_runtime, "cmdb_id", 2, ("timestamp", "kpi_name"),
             lambda m: f"  [{m.get('timestamp','')}] {m.get('cmdb_id','')}: {m.get('kpi_name','')} = {m.get('value','')}"),
            ("Service Logs", telemetry.logs_service, "cmdb_id", 2, ("timestamp",),
             lambda m: f"  [{m.get('timestamp','')}] {m.get('cmdb_id','')}: {str(m.get('value') or '')[:120]}"),
            ("Trace Spans", telemetry.traces, "cmdb_id", 2, ("timestamp",),
             lambda m: f"  [{m.get('timestamp','')}] {m.get('cmdb_id','')} → {m.get('operation_name','')} "
                       f"({m.get('duration','')}us, status={m.get('status_code','')})"),
        ]
        for title, rows, key, per_group, sort_keys, fmt in sections:
            if not rows:
                continue
            parts.append(f"\n--- {title} ---")
            parts.extend(fmt(r) for r in pick(rows, key, per_group, sort_keys))
        text = "\n".join(parts)
        return text[: int(token_budget * 3.5)]

    @staticmethod
    def _build_raw_context(
        telemetry: TelemetryWindow,
        token_budget: int,
    ) -> str:
        parts: list[str] = []
        parts.append(f"Cloudbed: {telemetry.cloudbed}")
        parts.append(f"Time Window: {telemetry.t_start} to {telemetry.t_end}")

        if telemetry.metrics_service:
            parts.append("\n--- Service Metrics ---")
            for m in telemetry.metrics_service[:20]:
                parts.append(
                    f"  {m.get('service','')}: rr={m.get('rr','')}, "
                    f"sr={m.get('sr','')}, mrt={m.get('mrt','')}ms, "
                    f"count={m.get('count','')}"
                )

        for mtype, mdata in [
            ("container", telemetry.metrics_container),
            ("node", telemetry.metrics_node),
            ("runtime", telemetry.metrics_runtime),
        ]:
            if mdata:
                parts.append(f"\n--- {mtype.capitalize()} Metrics ---")
                for m in mdata[:10]:
                    parts.append(
                        f"  {m.get('cmdb_id','')}: {m.get('kpi_name','')} = {m.get('value','')}"
                    )

        if telemetry.logs_service:
            parts.append("\n--- Service Logs ---")
            for log in telemetry.logs_service[:15]:
                parts.append(f"  [{log.get('timestamp','')}] {log.get('cmdb_id','')}: {str(log.get('value') or '')[:120]}")

        if telemetry.traces:
            parts.append("\n--- Trace Spans ---")
            trace_ids = set(s.get("trace_id", "") for s in telemetry.traces)
            parts.append(f"  {len(telemetry.traces)} spans across {len(trace_ids)} traces")
            for span in telemetry.traces[:10]:
                parts.append(
                    f"  [{span.get('timestamp','')}] {span.get('cmdb_id','')} "
                    f"\u2192 {span.get('operation_name','')} "
                    f"({span.get('duration','')}us, status={span.get('status_code','')})"
                )

        text = "\n".join(parts)
        max_chars = int(token_budget * 3.5)
        return text[:max_chars]
