#!/usr/bin/env python3
"""Build the training dataset from raw OpenRCA telemetry.

Usage:
    python -m scripts.build_dataset --config config.yaml
    python -m scripts.build_dataset --dataset-root D:/BINUS/Thesis/OpenRCA
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from src.config import Config
from src.data.canonicalizer import ComponentCanonicalizer
from src.data.incident_extractor import IncidentExtractor
from src.data.loader import TelemetryLoader
from src.graph.builder import EvidenceGraphBuilder
from src.graph.exporter import GraphExporter
from src.graph.feature_extractor import FeatureExtractor
from src.ranking.dataset_builder import TrainingDatasetBuilder
from src.utils.io_utils import ensure_dir
from src.utils.log_utils import setup_logger
from src.visualization.graph_viz import plot_evidence_graph

logger = setup_logger("build_dataset", level="INFO")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build training dataset from OpenRCA telemetry",
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config.yaml"),
        help="Path to config.yaml (default: ./config.yaml)",
    )
    parser.add_argument(
        "--dataset-root", type=str, default=None,
        help="Override dataset root directory",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Override output path for training_dataset.csv",
    )
    parser.add_argument(
        "--cloudbeds", type=str, nargs="+", default=None,
        help="Override cloudbeds to process (e.g. cloudbed-1 cloudbed-2)",
    )
    parser.add_argument(
        "--skip-traces", action="store_true", default=False,
        help="Include incidents even when trace data is unavailable",
    )
    parser.add_argument(
        "--export-graphs", action="store_true", default=False,
        help="Export graph images to output/figures/ and graph files to output/graphs/",
    )
    parser.add_argument(
        "--expand", action="store_true", default=False,
        help="Expand training data with cloudbed-2 incidents for denser cross-cloudbed signal",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    try:
        config = Config.from_yaml(args.config)
        logger.info("Loaded config from %s", args.config)
    except Exception as e:
        logger.error("Failed to load config from %s: %s", args.config, e)
        return 1

    if args.dataset_root:
        config.paths.dataset_root = args.dataset_root
    if args.cloudbeds:
        config.preprocessing.cloudbeds = args.cloudbeds

    dataset_path = (
        Path(args.output) if args.output
        else Path(config.paths.output_root) / "datasets" / "training_dataset.csv"
    )

    logger.info("Dataset root: %s", config.paths.dataset_root)
    logger.info("Cloudbeds: %s", config.preprocessing.cloudbeds)
    logger.info("Pre-window minutes: %d", config.preprocessing.pre_window_minutes)

    if args.expand:
        logger.info("--expand: including cloudbed-2 for dense cross-cloudbed training signal")
        config.preprocessing.cloudbeds = ["cloudbed-1", "cloudbed-2"]

    try:
        canonicalizer = ComponentCanonicalizer(config.paths.dataset_root)

        incident_extractor = IncidentExtractor(
            dataset_root=config.paths.dataset_root,
            pre_window_minutes=config.preprocessing.pre_window_minutes,
            cloudbeds=config.preprocessing.cloudbeds,
            dates=config.preprocessing.incident_dates,
            canonicalizer=canonicalizer,
        )

        incidents = incident_extractor.extract()
        logger.info(
            "Found %d incidents (%s)",
            len(incidents),
            {cb: sum(1 for i in incidents if i.cloudbed == cb)
             for cb in config.preprocessing.cloudbeds},
        )

        trace_available = [i for i in incidents if i.trace_available]
        trace_unavailable = [i for i in incidents if not i.trace_available]
        logger.info(
            "Trace available: %d incidents, unavailable: %d incidents (skipped)",
            len(trace_available), len(trace_unavailable),
        )

        if not trace_available:
            logger.warning("No incidents with trace data available. Nothing to build.")
            return 0

        builder = TrainingDatasetBuilder(
            incident_extractor=incident_extractor,
            loader=TelemetryLoader(config.paths.dataset_root),
            graph_builder=EvidenceGraphBuilder(canonicalizer),
            feature_extractor=FeatureExtractor(),
        )

        df = builder.build(output_path=dataset_path)
        stats = TrainingDatasetBuilder.get_statistics(df)

        logger.info("Dataset built successfully:")
        logger.info("  Nodes: %d", stats["total_nodes"])
        logger.info("  Incidents: %d", stats["total_incidents"])
        logger.info("  Features: %d", stats["n_features"])
        logger.info("  Positive ratio: %.4f", stats["positive_ratio"])
        logger.info("  Memory: %.2f MB", stats["memory_mb"])
        logger.info("  Saved to: %s", dataset_path)

        if args.expand:
            cb_counts = df["cloudbed"].value_counts().to_dict()
            logger.info("  Per cloudbed: %s", cb_counts)

        # --- Export graphs (optional) ---
        if args.export_graphs:
            figures_dir = Path(config.paths.output_root) / "figures"
            graphs_dir = Path(config.paths.output_root) / "graphs"
            ensure_dir(figures_dir)
            ensure_dir(graphs_dir)
            logger.info("Exporting graphs to %s and %s", figures_dir, graphs_dir)

            loader = TelemetryLoader(config.paths.dataset_root)
            gbuilder = EvidenceGraphBuilder(canonicalizer)

            for inc in trace_available:
                try:
                    telemetry = loader.get_telemetry_window(inc)
                    g = gbuilder.build(inc, telemetry)
                    plot_evidence_graph(
                        g, output_path=figures_dir / f"{inc.incident_id}.png",
                    )
                    GraphExporter.to_joblib(g, graphs_dir / f"{inc.incident_id}.joblib")
                    GraphExporter.to_graphml(g, graphs_dir / f"{inc.incident_id}.graphml")
                    logger.info("  Exported: %s (%d nodes, %d edges)",
                                inc.incident_id, len(g.nodes), len(g.edges))
                except Exception as e:
                    logger.warning("  Failed to export graph for %s: %s", inc.incident_id, e)

    except Exception as e:
        logger.exception("Failed to build dataset: %s", e)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
