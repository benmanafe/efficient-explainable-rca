#!/usr/bin/env python3
"""Run root-cause inference on a specific incident.

Uses a trained model to rank components and optionally generates an LLM explanation.

Usage:
    python -m scripts.infer_incident --incident cloudbed-1_2022-03-20_0900
    python -m scripts.infer_incident --cloudbed cloudbed-1 --date 2022-03-20 --window 0900
    python -m scripts.infer_incident --incident ... --llm
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from src.config import Config
from src.data.canonicalizer import ComponentCanonicalizer
from src.data.incident_extractor import IncidentExtractor
from src.data.loader import TelemetryLoader
from src.graph.builder import EvidenceGraphBuilder
from src.graph.feature_extractor import FeatureExtractor
from src.llm.context_builder import LLMContextBuilder
from src.llm.explainer import RCAExplainer
from src.llm.inference import LLMClient
from src.llm.parser import ResponseParser
from src.ranking.ranker import EvidenceRanker
from src.utils.io_utils import ensure_dir
from src.utils.log_utils import setup_logger
from src.visualization.graph_viz import plot_evidence_graph

logger = setup_logger("infer_incident", level="INFO")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run root-cause inference on an incident",
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config.yaml"),
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--incident", type=str, default=None,
        help="Incident ID (e.g. cloudbed-1_2022-03-20_0900)",
    )
    parser.add_argument(
        "--cloudbed", type=str, default=None,
        help="Cloudbed name (e.g. cloudbed-1)",
    )
    parser.add_argument(
        "--date", type=str, default=None,
        help="Date (e.g. 2022-03-20)",
    )
    parser.add_argument(
        "--window", type=str, default=None,
        help="Window start time HHMM (e.g. 0900)",
    )
    parser.add_argument(
        "--model-dir", type=Path, default=None,
        help="Override model directory (default: {output_root}/models)",
    )
    parser.add_argument(
        "--top-k", type=int, default=5,
        help="Number of top suspects to show (default: 5)",
    )
    parser.add_argument(
        "--llm", action="store_true", default=False,
        help="Generate LLM explanation (requires OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--ollama", type=str, nargs="?", const=None, default=None,
        help="Use local Ollama model (default: from config.yaml ollama_model). "
             "E.g. --ollama, --ollama qwen3.5:9b",
    )
    parser.add_argument(
        "--viz", "--visualize", action="store_true", default=False,
        help="Save Evidence Graph visualization to output/figures/",
    )
    parser.add_argument(
        "--shap", action="store_true", default=False,
        help="Show SHAP feature contributions for top suspects",
    )
    return parser.parse_args(argv)


def _find_incident(
    extractor: IncidentExtractor,
    cloudbed: str,
    date: str,
    window: str,
) -> dict | None:
    for inc in extractor.extract():
        expected_id = f"{cloudbed}_{date}_{window}"
        if inc.incident_id == expected_id:
            return inc
    return None


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    try:
        config = Config.from_yaml(args.config)
    except Exception as e:
        logger.error("Failed to load config: %s", e)
        return 1

    model_dir = (
        args.model_dir
        if args.model_dir
        else Path(config.paths.output_root) / "models"
    )

    canonicalizer = ComponentCanonicalizer(config.paths.dataset_root)
    loader = TelemetryLoader(config.paths.dataset_root)
    graph_builder = EvidenceGraphBuilder(canonicalizer)

    # --- Find the incident ---
    if args.incident:
        parts = args.incident.split("_")
        if len(parts) >= 3:
            cloudbed, date = parts[0], parts[1]
            window = parts[2]
        else:
            logger.error(
                "Invalid incident ID format: %s. Expected: cloudbed_DATE_HHMM",
                args.incident,
            )
            return 1
    elif args.cloudbed and args.date and args.window:
        cloudbed, date, window = args.cloudbed, args.date, args.window
    else:
        logger.error(
            "Provide --incident OR (--cloudbed + --date + --window)"
        )
        return 1

    incident_id = f"{cloudbed}_{date}_{window}"
    logger.info("Looking for incident: %s", incident_id)

    try:
        extractor = IncidentExtractor(
            dataset_root=config.paths.dataset_root,
            pre_window_minutes=config.preprocessing.pre_window_minutes,
            cloudbeds=[cloudbed],
            dates=[date],
            canonicalizer=canonicalizer,
        )
        incidents = extractor.extract()
        incident = next(
            (i for i in incidents if i.incident_id == incident_id), None
        )
    except Exception as e:
        logger.error("Failed to extract incidents: %s", e)
        return 1

    if incident is None:
        logger.error("Incident not found: %s", incident_id)
        logger.info("Available incidents for %s on %s:", cloudbed, date)
        for i in incidents:
            logger.info("  %s", i.incident_id)
        return 1

    logger.info(
        "Found incident: %s | window=%d-%d | labels=%d",
        incident.incident_id,
        incident.window_start, incident.window_end,
        len(incident.labels),
    )
    for l in incident.labels:
        logger.info("  Label: %s | %s | %s", l.component, l.reason, l.level)

    # --- Build Evidence Graph ---
    logger.info("Loading telemetry and building Evidence Graph...")
    try:
        telemetry = loader.get_telemetry_window(incident)
        graph = graph_builder.build(incident, telemetry)
    except Exception as e:
        logger.error("Failed to build Evidence Graph: %s", e)
        return 1

    s = graph.summary()
    logger.info(
        "Graph: %d nodes, %d edges, %d traces",
        s["n_nodes"], s["n_edges"], s["n_traces"],
    )

    # --- Rank nodes ---
    model_path = model_dir / "evidence_ranker.joblib"
    scaler_path = model_dir / "feature_scaler.joblib"
    if not model_path.exists() or not scaler_path.exists():
        logger.error(
            "Model files not found in %s. Run 'python -m scripts.train_model' first.",
            model_dir,
        )
        logger.info("  Expected: %s", model_path)
        logger.info("  Expected: %s", scaler_path)
        return 1

    logger.info("Ranking nodes with trained model...")
    try:
        ranker = EvidenceRanker(
            model_path, scaler_path,
            shap_path=model_dir / "shap_explainer.joblib",
        )
        ranked = ranker.rank(graph)
    except Exception as e:
        logger.error("Ranking failed: %s", e)
        return 1

    print(f"\n{'='*60}")
    print(f"Top {args.top_k} Ranked Suspects for {incident_id}")
    print(f"{'='*60}")
    for i, (node_id, prob) in enumerate(ranked[:args.top_k], 1):
        node = graph.nodes.get(node_id)
        rc_mark = "  <- ROOT CAUSE" if node and node.is_root_cause else ""
        reason = f" ({node.root_cause_reason})" if node and node.root_cause_reason else ""
        print(f"  {i}. {node_id} (probability: {prob:.4f}){rc_mark}{reason}")

    # --- SHAP Explanation (optional) ---
    if args.shap:
        try:
            explain_data = ranker.explain_predictions(graph, top_k=args.top_k)
            if explain_data["shap_values"]:
                print(f"\n{'='*60}")
                print("SHAP Feature Contributions (top 5 features per suspect)")
                print(f"{'='*60}")
                for nid, contributions in explain_data["shap_values"].items():
                    print(f"  {nid}:")
                    for feat, val in contributions[:5]:
                        arrow = "+" if val > 0 else ""
                        print(f"    {feat}: {arrow}{val:.4f}")
        except Exception as e:
            logger.warning("Failed to compute SHAP values: %s", e)

    # --- LLM Explanation (optional) ---
    if args.llm or args.ollama:
        logger.info("Generating LLM explanation...")
        try:
            if args.ollama is not None:
                config.llm.ollama_model = args.ollama if args.ollama else config.llm.ollama_model
            llm_client = LLMClient(config.llm)
            explainer = RCAExplainer(
                context_builder=LLMContextBuilder(token_budget=8000),
                llm=llm_client,
                parser=ResponseParser(),
            )
            result = explainer.explain(
                graph, ranked_nodes=ranked[:5], incident=incident,
            )
            print(f"\n{'='*60}")
            print("LLM RCA Explanation")
            print(f"{'='*60}")
            print(f"  Predicted component: {result['predicted_component']}")
            print(f"  Predicted timestamp: {result['predicted_timestamp']}")
            print(f"  Predicted reason:    {result['predicted_reason']}")
            print(f"  Valid:               {result['valid']}")
            if result.get("explanation"):
                print(f"  Explanation:         {result['explanation']}")
            if result.get("validation_errors"):
                print(f"  Validation errors:   {result['validation_errors']}")
            raw_resp = result.get("raw_response", "")
            if raw_resp:
                logger.info("Raw LLM response (%d chars): %s", len(raw_resp), raw_resp[:500])
        except Exception as e:
            logger.error("LLM explanation failed: %s", e)
            return 1

    # --- Print ground truth comparison ---
    if incident.labels:
        print(f"\n{'='*60}")
        print("Ground Truth")
        print(f"{'='*60}")
        for l in incident.labels:
            print(f"  Component: {l.component}")
            print(f"  Reason:    {l.reason}")
            print(f"  Time:      {l.timestamp}")

    # --- Visualize (after LLM, so predicted_component is available) ---
    if args.viz:
        figures_dir = Path(config.paths.output_root) / "figures"
        ensure_dir(figures_dir)
        out_path = figures_dir / f"{incident.incident_id}.png"
        try:
            focus_set = [l.component for l in incident.labels]
            focus_set.extend(nid for nid, _ in ranked[:3])
            pred_comp = result.get("predicted_component", "") if "result" in dir() else ""
            plot_evidence_graph(
                graph, ranked_nodes=ranked,
                output_path=out_path, focus_nodes=focus_set,
                predicted_component=pred_comp,
            )
            logger.info("Graph visualization saved to: %s", out_path)
        except Exception as e:
            logger.warning("Failed to save graph visualization: %s", e)

    return 0


if __name__ == "__main__":
    sys.exit(main())
