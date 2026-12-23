from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from openai import APIConnectionError, APIError, APITimeoutError, RateLimitError

from cross_infra.config import (
    CROSS_DIR,
    DATASET_PATH,
    EXISTING_RESULTS_DIR,
    EXISTING_FILES,
    FOLDS,
    build_llm_config,
)
from src.config import Config
from src.data.canonicalizer import ComponentCanonicalizer
from src.data.incident_extractor import IncidentExtractor
from src.data.loader import TelemetryLoader
from src.graph.builder import EvidenceGraphBuilder
from src.llm.context_builder import LLMContextBuilder
from src.llm.explainer import RCAExplainer
from src.llm.inference import LLMClient
from src.llm.parser import ResponseParser
from src.ranking.ranker import EvidenceRanker
from src.utils.io_utils import ensure_dir

logger = logging.getLogger(__name__)

TARGET_INFRA = "cloudbed-1"
SOURCE_INFRA = "cloudbed-2"
TARGET_EXPERIMENTS = ["Exp4_ranked_no_shap", "Exp5_ranked_shap"]
LLM_TOKEN_BUDGET = 4000
LLM_TOP_K = 5


def write_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def load_existing_results() -> dict[str, pd.DataFrame]:
    results: dict[str, pd.DataFrame] = {}
    for experiment in [
        "Exp1_raw_telemetry",
        "Exp2_evidence_graph",
        "Exp3_graph_no_rank_4k",
        "Exp4_ranked_no_shap",
        "Exp5_ranked_shap",
    ]:
        path = EXISTING_RESULTS_DIR / EXISTING_FILES[experiment]
        frame = pd.read_csv(path)
        results[experiment] = frame
    return results


def prepare_incidents(
    base_config: Config,
    dataset: pd.DataFrame,
) -> tuple[list[Any], ComponentCanonicalizer, TelemetryLoader, EvidenceGraphBuilder]:
    canonicalizer = ComponentCanonicalizer(base_config.paths.dataset_root)
    extractor = IncidentExtractor(
        dataset_root=base_config.paths.dataset_root,
        pre_window_minutes=base_config.preprocessing.pre_window_minutes,
        cloudbeds=base_config.preprocessing.cloudbeds,
        dates=base_config.preprocessing.incident_dates,
        canonicalizer=canonicalizer,
    )
    dataset_ids = set(dataset["incident_id"].unique().tolist())
    target_ids = set(
        dataset.loc[dataset["cloudbed"] == TARGET_INFRA, "incident_id"].unique().tolist()
    )
    incidents = [
        incident
        for incident in extractor.extract()
        if incident.trace_available
        and incident.incident_id in dataset_ids
        and incident.incident_id in target_ids
    ]
    incidents.sort(key=lambda item: item.incident_id)
    if len(incidents) != len(target_ids):
        missing = sorted(target_ids - {item.incident_id for item in incidents})
        raise RuntimeError(f"Missing incidents for LLM run: {missing}")
    loader = TelemetryLoader(base_config.paths.dataset_root)
    graph_builder = EvidenceGraphBuilder(canonicalizer)
    return incidents, canonicalizer, loader, graph_builder


def build_graphs(
    incidents: list[Any],
    loader: TelemetryLoader,
    graph_builder: EvidenceGraphBuilder,
) -> dict[str, Any]:
    graphs: dict[str, Any] = {}
    for index, incident in enumerate(incidents, start=1):
        telemetry = loader.get_telemetry_window(incident)
        graphs[incident.incident_id] = graph_builder.build(incident, telemetry)
        logger.info("Built graph %d/%d: %s", index, len(incidents), incident.incident_id)
    return graphs


class SeededLLMClient(LLMClient):
    def __init__(self, config: Any, seed: int):
        super().__init__(config)
        self._seed = seed

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = True,
    ) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
            "seed": self._seed,
        }
        if json_mode and not self._is_ollama:
            kwargs["response_format"] = {"type": "json_object"}
        if self._is_ollama:
            kwargs["extra_body"] = {
                "options": {
                    "num_ctx": self._num_ctx,
                    "seed": self._seed,
                    "temperature": self._temperature,
                    "num_predict": self._max_tokens,
                }
            }

        estimated = max(
            1, math.ceil((len(user_prompt) + len(system_prompt)) / 3)
        )
        self._rate_limit(estimated_tokens=estimated)

        t_start = time.perf_counter()
        last_exception: Exception | None = None

        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.chat.completions.create(**kwargs)
                latency = (time.perf_counter() - t_start) * 1000
                logger.info(
                    "LLM request completed in %.0fms (attempt %d/%d, seed=%s)",
                    latency, attempt + 1, self._max_retries + 1, self._seed,
                )
                return response.choices[0].message.content or ""
            except RateLimitError as exc:
                last_exception = exc
                if attempt < self._max_retries:
                    time.sleep(2 ** attempt)
                else:
                    raise
            except APITimeoutError as exc:
                last_exception = exc
                if attempt < self._max_retries:
                    time.sleep(2 ** attempt)
                else:
                    raise
            except APIConnectionError as exc:
                last_exception = exc
                if attempt < self._max_retries:
                    time.sleep(2 ** attempt)
                else:
                    raise
            except APIError as exc:
                last_exception = exc
                if (
                    attempt < self._max_retries
                    and 500 <= (exc.status_code or 0) < 600
                ):
                    time.sleep(2 ** attempt)
                else:
                    raise

        raise RuntimeError(
            f"LLM request failed after {self._max_retries + 1} attempts."
        ) from last_exception


def make_llm(seed: int | None) -> LLMClient:
    config = build_llm_config()
    if seed is None:
        return LLMClient(config)
    return SeededLLMClient(config, seed)


def experiment_inputs(
    experiment: str,
    graph: Any,
    ranker: EvidenceRanker,
) -> tuple[list[tuple[str, float]], dict[str, list[tuple[str, float]]] | None]:
    if experiment == "Exp4_ranked_no_shap":
        return ranker.top_k(graph, LLM_TOP_K), None
    if experiment == "Exp5_ranked_shap":
        explanation = ranker.explain_predictions(graph, top_k=LLM_TOP_K)
        return explanation.get("ranked", []), explanation.get("shap_values")
    raise ValueError(f"Unsupported experiment for LLM rerun: {experiment}")


def seed_label(seed: int | None) -> str:
    return "none" if seed is None else str(seed)


def run_experiment_for_seed(
    experiment: str,
    seed: int | None,
    incidents: list[Any],
    graphs: dict[str, Any],
    ranker: EvidenceRanker,
    resume: bool,
) -> pd.DataFrame:
    output_path = CROSS_DIR / "llm" / (
        f"{experiment}_{TARGET_INFRA}_seed{seed_label(seed)}.csv"
    )
    ensure_dir(output_path.parent)
    completed: set[str] = set()
    existing_rows: list[dict[str, Any]] = []
    if resume and output_path.exists():
        existing = pd.read_csv(output_path)
        completed = set(existing["incident_id"].astype(str).tolist())
        existing_rows = existing.to_dict("records")
        logger.info(
            "Resuming %s seed=%s with %d completed incidents",
            experiment, seed_label(seed), len(completed),
        )

    llm = make_llm(seed)
    explainer = RCAExplainer(
        context_builder=LLMContextBuilder(token_budget=LLM_TOKEN_BUDGET),
        llm=llm,
        parser=ResponseParser(),
    )
    snippet_builder = LLMContextBuilder(token_budget=LLM_TOKEN_BUDGET)
    rows: list[dict[str, Any]] = list(existing_rows)

    for incident in incidents:
        if incident.incident_id in completed:
            continue
        graph = graphs[incident.incident_id]
        ranked_nodes, shap_data = experiment_inputs(experiment, graph, ranker)
        snippet_context, _ = snippet_builder.build_context(
            graph, ranked_nodes=ranked_nodes, shap_data=shap_data
        )
        result = explainer.explain(
            graph,
            ranked_nodes=ranked_nodes,
            incident=incident,
            original_instruction=(
                incident.original_instructions[0]
                if incident.original_instructions
                else None
            ),
            shap_data=shap_data,
        )
        result["context_snippet"] = snippet_context[:200]
        result["experiment"] = experiment
        result["model_fold"] = "B"
        result["llm_seed"] = seed_label(seed)
        result["reused"] = False
        rows.append(result)
        pd.DataFrame(rows).to_csv(output_path, index=False)
        logger.info(
            "Ran %s seed=%s for %s (%d/%d)",
            experiment, seed_label(seed), incident.incident_id,
            len(rows), len(incidents),
        )

    frame = pd.DataFrame(rows)
    frame = frame.sort_values("incident_id", kind="stable").reset_index(drop=True)
    frame.to_csv(output_path, index=False)
    return frame


def combine_with_reused(
    new_frame: pd.DataFrame,
    existing_frame: pd.DataFrame,
    experiment: str,
) -> pd.DataFrame:
    reused = existing_frame[
        existing_frame["incident_id"].astype(str).str.startswith(SOURCE_INFRA + "_")
    ].copy()
    reused["experiment"] = experiment
    reused["model_fold"] = "A"
    reused["llm_seed"] = "reused"
    reused["reused"] = True
    combined = pd.concat([reused, new_frame], ignore_index=True, sort=False)
    combined = combined.sort_values("incident_id", kind="stable").reset_index(drop=True)
    combined["cloudbed"] = combined["incident_id"].astype(str).str.split("_").str[0]
    return combined


def verify_graph_ranking(
    incidents: list[Any],
    graphs: dict[str, Any],
    ranker: EvidenceRanker,
    pooled_rankings: pd.DataFrame,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for incident in incidents:
        graph = graphs[incident.incident_id]
        graph_ranked = ranker.rank(graph)
        graph_nodes = [node for node, _ in graph_ranked]
        graph_probs = np.array([prob for _, prob in graph_ranked])
        pooled = pooled_rankings[
            pooled_rankings["incident_id"] == incident.incident_id
        ].sort_values("rank")
        pooled_nodes = pooled["node_id"].tolist()
        pooled_probs = pooled["predicted_prob"].to_numpy(dtype=float)
        same_nodes = set(graph_nodes) == set(pooled_nodes)
        same_order = graph_nodes == pooled_nodes
        max_diff = None
        if same_nodes:
            pooled_lookup = dict(zip(pooled_nodes, pooled_probs))
            aligned = np.array([pooled_lookup[node] for node in graph_nodes])
            max_diff = float(np.max(np.abs(graph_probs - aligned))) if len(aligned) else 0.0
        rows.append({
            "incident_id": incident.incident_id,
            "n_graph_nodes": len(graph_nodes),
            "n_pooled_nodes": len(pooled_nodes),
            "same_node_set": bool(same_nodes),
            "same_full_order": bool(same_order),
            "top5_same": bool(graph_nodes[:5] == pooled_nodes[:5]),
            "max_abs_probability_difference": max_diff,
        })
    frame = pd.DataFrame(rows)
    payload = {
        "n_incidents": int(len(frame)),
        "same_node_set_count": int(frame["same_node_set"].sum()),
        "same_full_order_count": int(frame["same_full_order"].sum()),
        "top5_same_count": int(frame["top5_same"].sum()),
        "max_abs_probability_difference": (
            float(frame["max_abs_probability_difference"].dropna().max())
            if frame["max_abs_probability_difference"].notna().any()
            else None
        ),
        "all_match": bool(
            frame["same_node_set"].all()
            and frame["same_full_order"].all()
            and frame["top5_same"].all()
        ),
    }
    frame.to_csv(CROSS_DIR / "graph_vs_pooled_ranking_check.csv", index=False)
    write_json(CROSS_DIR / "graph_vs_pooled_ranking_check.json", payload)
    return payload


def run_llm_rerun(
    base_config: Config,
    optional_seeds: list[int] | None = None,
    resume: bool = True,
) -> dict[str, Any]:
    ensure_dir(CROSS_DIR / "llm")
    dataset = pd.read_csv(DATASET_PATH)
    pooled_path = CROSS_DIR / "pooled_rankings.csv"
    if not pooled_path.exists():
        raise FileNotFoundError(
            f"Pooled rankings not found at {pooled_path}; run the ranking step first"
        )
    pooled_rankings = pd.read_csv(pooled_path)
    existing = load_existing_results()

    incidents, _, loader, graph_builder = prepare_incidents(base_config, dataset)
    logger.info("Preparing %d %s incidents", len(incidents), TARGET_INFRA)
    graphs = build_graphs(incidents, loader, graph_builder)

    model_dir = CROSS_DIR / "fold_B" / "models"
    ranker = EvidenceRanker(
        model_dir / "evidence_ranker.joblib",
        model_dir / "feature_scaler.joblib",
        shap_path=model_dir / "shap_explainer.joblib",
    )

    graph_check = verify_graph_ranking(
        incidents, graphs, ranker, pooled_rankings
    )

    run_summary: dict[str, Any] = {
        "model": build_llm_config().ollama_model,
        "temperature": build_llm_config().temperature,
        "max_tokens": build_llm_config().max_tokens,
        "token_budget": LLM_TOKEN_BUDGET,
        "top_k": LLM_TOP_K,
        "target_infra": TARGET_INFRA,
        "source_infra": SOURCE_INFRA,
        "n_target_incidents": len(incidents),
        "graph_ranking_check": graph_check,
        "runs": [],
    }

    for experiment in TARGET_EXPERIMENTS:
        start = time.perf_counter()
        main_frame = run_experiment_for_seed(
            experiment, None, incidents, graphs, ranker, resume
        )
        elapsed = time.perf_counter() - start
        combined = combine_with_reused(main_frame, existing[experiment], experiment)
        combined.to_csv(CROSS_DIR / f"combined_{experiment}.csv", index=False)
        run_summary["runs"].append({
            "experiment": experiment,
            "seed": "none",
            "n_rows": int(len(combined)),
            "n_target_rows": int(len(main_frame)),
            "elapsed_seconds": round(elapsed, 2),
            "elapsed_minutes": round(elapsed / 60.0, 3),
        })
        logger.info(
            "Completed %s main run in %.1f minutes", experiment, elapsed / 60.0
        )

        for seed in optional_seeds or []:
            start_seed = time.perf_counter()
            seeded_frame = run_experiment_for_seed(
                experiment, seed, incidents, graphs, ranker, resume=resume
            )
            elapsed_seed = time.perf_counter() - start_seed
            seeded_combined = combine_with_reused(
                seeded_frame, existing[experiment], experiment
            )
            seeded_combined.to_csv(
                CROSS_DIR / f"combined_{experiment}_seed{seed}.csv", index=False
            )
            run_summary["runs"].append({
                "experiment": experiment,
                "seed": seed,
                "n_rows": int(len(seeded_combined)),
                "n_target_rows": int(len(seeded_frame)),
                "elapsed_seconds": round(elapsed_seed, 2),
                "elapsed_minutes": round(elapsed_seed / 60.0, 3),
            })
            logger.info(
                "Completed %s seed=%d in %.1f minutes",
                experiment, seed, elapsed_seed / 60.0,
            )

    write_json(CROSS_DIR / "llm_run_summary.json", run_summary)
    return run_summary
