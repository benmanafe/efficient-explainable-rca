from __future__ import annotations

import logging
import time
from typing import Any

from src.data.types import Incident, TaskType
from src.graph.evidence_graph import EvidenceGraph
from src.llm.context_builder import LLMContextBuilder
from src.llm.inference import LLMClient
from src.llm.parser import ResponseParser
from src.llm.prompts import SYSTEM_PROMPT, build_user_prompt as build_prompt

logger = logging.getLogger(__name__)


class RCAExplainer:
    def __init__(
        self,
        context_builder: LLMContextBuilder,
        llm: LLMClient,
        parser: ResponseParser,
    ):
        self._context_builder = context_builder
        self._llm = llm
        self._parser = parser

    def explain(
        self,
        graph: EvidenceGraph,
        ranked_nodes: list[tuple[str, float]] | None,
        incident: Incident,
        original_instruction: str | None = None,
        shap_data: dict[str, list[tuple[str, float]]] | None = None,
        context_override: str | None = None,
    ) -> dict[str, Any]:
        task_type = incident.task_types[0] if incident.task_types else TaskType.ALL_THREE

        if context_override is not None:
            # Raw-telemetry baseline (Exp. 1): the caller supplies the context
            # verbatim instead of the Evidence Graph context.
            context = context_override
            tokens = self._context_builder._estimate_tokens(context)
        else:
            context, tokens = self._context_builder.build_context(
                graph, ranked_nodes=ranked_nodes, task_type=task_type,
                shap_data=shap_data,
            )

        system_prompt = SYSTEM_PROMPT

        user_prompt = build_prompt(
            context, task_type, original_instruction=original_instruction,
            include_example=True,
        )

        t_start = time.perf_counter()
        raw_response = ""
        try:
            raw_response = self._llm.complete(system_prompt, user_prompt, json_mode=True)
            latency_ms = round((time.perf_counter() - t_start) * 1000, 2)

            prediction = self._parser.parse(raw_response)
            validation_errors = self._parser.validate(
                prediction, graph=graph, incident=incident,
            )
        except Exception as e:
            logger.error("LLM explain failed for %s: %s", incident.incident_id, e)
            latency_ms = round((time.perf_counter() - t_start) * 1000, 2)
            prediction = {"component": "", "timestamp": "", "reason": "", "explanation": ""}
            validation_errors = [str(e)]

        return {
            "incident_id": incident.incident_id,
            "task_type": task_type.value,
            "predicted_component": prediction.get("component", ""),
            "predicted_timestamp": prediction.get("timestamp", ""),
            "predicted_reason": prediction.get("reason", ""),
            "explanation": prediction.get("explanation", ""),
            "ground_truth_components": [l.component for l in incident.labels],
            "ground_truth_reasons": [l.reason for l in incident.labels],
            "ground_truth_timestamps": [l.timestamp for l in incident.labels],
            "tokens_used": tokens,
            "latency_ms": latency_ms,
            "valid": len(validation_errors) == 0,
            "validation_errors": validation_errors,
            "raw_response": raw_response,
        }
