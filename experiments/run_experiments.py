#!/usr/bin/env python3
"""Run all 4 experiments and export publication-ready results.

Usage:
    python -m experiments.run_experiments --config config.yaml
    python -m experiments.run_experiments --dataset-root D:/BINUS/Thesis/OpenRCA --incidents 5

The script:
  1. Builds the training dataset from raw telemetry
  2. Trains the evidence ranking model
  3. Runs Experiment 1 (raw telemetry + LLM)
  4. Runs Experiment 2 (Evidence Graph + LLM)
  5. Runs Experiment 4 (Evidence Graph + 4K budget, no ranking) [DECONFOUNDING]
  6. Runs Experiment 3 (Evidence Graph + Evidence Ranking + LLM)
  7. Computes Accuracy, SBERT, RCC, latency, token stats
  8. Exports summary.csv and summary.tex
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src.config import Config
from src.data.canonicalizer import ComponentCanonicalizer
from src.data.incident_extractor import IncidentExtractor
from src.data.loader import TelemetryLoader
from src.experiments.configs import EXPERIMENT_CONFIGS
from src.experiments.reporter import ResultReporter
from src.experiments.runner import ExperimentRunner
from src.experiments.stats import run_statistical_tests
from src.graph.builder import EvidenceGraphBuilder
from src.graph.feature_extractor import FeatureExtractor
from src.llm.context_builder import LLMContextBuilder
from src.llm.explainer import RCAExplainer
from src.llm.inference import LLMClient
from src.llm.parser import ResponseParser
from src.ranking.dataset_builder import TrainingDatasetBuilder
from src.ranking.ranker import EvidenceRanker
from src.ranking.train import RankerTrainer
from src.utils.log_utils import setup_logger

logger = setup_logger("run_experiments", level="INFO")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run all 4 experiments and export publication-ready results",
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
        help="Override output directory",
    )
    parser.add_argument(
        "--cloudbeds", type=str, nargs="+", default=None,
        help="Cloudbeds to process (default: from config)",
    )
    parser.add_argument(
        "--incidents", type=int, default=None,
        help="Limit to N incidents for testing (default: all)",
    )
    parser.add_argument(
        "--skip-dataset", action="store_true", default=False,
        help="Skip dataset building; use existing training_dataset.csv",
    )
    parser.add_argument(
        "--skip-training", action="store_true", default=False,
        help="Skip model training; use existing evidence_ranker.joblib",
    )
    parser.add_argument(
        "--run-experiments", type=str, nargs="*",
        choices=["exp1", "exp2", "exp3", "exp4", "exp5", "all"],
        default=["all"],
        help="Which experiments to run (default: all)",
    )
    parser.add_argument(
        "--ollama", type=str, nargs="?", const=None, default=None,
        help="Use local Ollama model (default: from config.yaml ollama_model). "
             "E.g. --ollama, --ollama qwen3.5:9b",
    )
    parser.add_argument(
        "--tag", type=str, default=None,
        help="Tag for result filenames (e.g. --tag llama31 saves "
             "per_incident_llama31_*.csv). Default: timestamp.",
    )
    return parser.parse_args(argv)


def _step_build_dataset(config: Config, args: argparse.Namespace) -> Path:
    logger.info("=" * 60)
    logger.info("STEP 1: Building training dataset")
    logger.info("=" * 60)

    if args.output:
        dataset_path = Path(args.output)
        if dataset_path.suffix != ".csv":
            dataset_path = dataset_path / "datasets" / "training_dataset.csv"
    else:
        dataset_path = Path(config.paths.output_root) / "datasets" / "training_dataset.csv"

    if args.skip_dataset and dataset_path.exists():
        logger.info("Skipping dataset build (--skip-dataset). Using: %s", dataset_path)
        return dataset_path

    canonicalizer = ComponentCanonicalizer(config.paths.dataset_root)
    incident_extractor = IncidentExtractor(
        dataset_root=config.paths.dataset_root,
        pre_window_minutes=config.preprocessing.pre_window_minutes,
        cloudbeds=config.preprocessing.cloudbeds,
        dates=config.preprocessing.incident_dates,
        canonicalizer=canonicalizer,
    )

    incidents = incident_extractor.extract()
    trace_avail = [i for i in incidents if i.trace_available]
    logger.info("Incidents: %d total, %d with trace data", len(incidents), len(trace_avail))

    if args.incidents and args.incidents < len(trace_avail):
        trace_avail = trace_avail[: args.incidents]
        logger.info("Limited to %d incidents for testing", len(trace_avail))

    builder = TrainingDatasetBuilder(
        incident_extractor=incident_extractor,
        loader=TelemetryLoader(config.paths.dataset_root),
        graph_builder=EvidenceGraphBuilder(canonicalizer),
        feature_extractor=FeatureExtractor(),
    )

    df = builder.build(output_path=dataset_path)
    stats = TrainingDatasetBuilder.get_statistics(df)
    logger.info(
        "Dataset: %d nodes, %d incidents, %d features, positive ratio=%.4f",
        stats["total_nodes"], stats["total_incidents"],
        stats["n_features"], stats["positive_ratio"],
    )
    return dataset_path


def _step_train_model(config: Config, args: argparse.Namespace,
                      dataset_path: Path) -> tuple[EvidenceRanker | None, str | None]:
    logger.info("=" * 60)
    logger.info("STEP 2: Training evidence ranking model")
    logger.info("=" * 60)

    if args.output:
        out = Path(args.output)
        models_dir = out / "models" if out.suffix != ".csv" else out.parent / "models"
    else:
        models_dir = Path(config.paths.output_root) / "models"
    model_path = models_dir / "evidence_ranker.joblib"
    scaler_path = models_dir / "feature_scaler.joblib"

    if args.skip_training and model_path.exists() and scaler_path.exists():
        logger.info("Skipping training (--skip-training). Using existing model: %s", model_path)
        try:
            ranker = EvidenceRanker(
                model_path, scaler_path,
                shap_path=models_dir / "shap_explainer.joblib",
            )
            # Get feature count for logging -- load the importance file
            imp_path = models_dir / "feature_importance.csv"
            if imp_path.exists():
                imp_df = pd.read_csv(imp_path)
                logger.info("Loaded model with %d features", len(imp_df))
            return ranker, str(models_dir)
        except Exception as e:
            logger.warning("Failed to load existing model: %s. Re-training.", e)

    logger.info("Loading dataset from: %s", dataset_path)
    df = pd.read_csv(dataset_path)
    logger.info(
        "Dataset: %d rows, %d incidents, positive ratio=%.4f",
        len(df), df["incident_id"].nunique(), df["is_root_cause"].mean(),
    )

    trainer = RankerTrainer(config)
    model, pipeline, metrics = trainer.train(df)

    ranker = EvidenceRanker(
        model_path, scaler_path,
        shap_path=models_dir / "shap_explainer.joblib",
    )
    logger.info(
        "Training complete: CV Accuracy=%.4f +/- %.4f, Features=%d",
        metrics.get("cv_accuracy", 0), metrics.get("cv_accuracy_std", 0),
        metrics.get("n_features", 0),
    )
    return ranker, str(models_dir)


def _step_run_experiments(
    config: Config, args: argparse.Namespace,
    ranker: EvidenceRanker | None,
) -> dict[str, pd.DataFrame]:
    logger.info("=" * 60)
    logger.info("STEP 3: Running experiments")
    logger.info("=" * 60)

    # Determine which experiment configs to run
    if "all" in (args.run_experiments or ["all"]):
        configs_to_run = EXPERIMENT_CONFIGS
    else:
        configs_to_run = [
            c for c in EXPERIMENT_CONFIGS
            if any(c.name.startswith(e) for e in args.run_experiments)
        ]

    logger.info("Experiments to run: %s", [c.name for c in configs_to_run])

    # Apply --ollama override
    if args.ollama is not None:
        config.llm.ollama_model = args.ollama if args.ollama else config.llm.ollama_model

    # Build components
    canonicalizer = ComponentCanonicalizer(config.paths.dataset_root)
    loader = TelemetryLoader(config.paths.dataset_root)
    graph_builder = EvidenceGraphBuilder(canonicalizer)

    # Shared LLM client (one instance)
    try:
        llm_client = LLMClient(config.llm)
    except ValueError as e:
        logger.warning("LLM client init failed: %s. Experiments 2/3 will not produce LLM output.", e)
        llm_client = None

    explainer = RCAExplainer(
        context_builder=LLMContextBuilder(token_budget=8000),
        llm=llm_client,
        parser=ResponseParser(),
    ) if llm_client else None

    # Extract incidents
    incident_extractor = IncidentExtractor(
        dataset_root=config.paths.dataset_root,
        pre_window_minutes=config.preprocessing.pre_window_minutes,
        cloudbeds=config.preprocessing.cloudbeds,
        dates=config.preprocessing.incident_dates,
        canonicalizer=canonicalizer,
    )
    incidents = incident_extractor.extract()
    trace_avail = [i for i in incidents if i.trace_available]
    if args.incidents and args.incidents < len(trace_avail):
        trace_avail = trace_avail[: args.incidents]

    if not trace_avail:
        logger.error("No incidents with trace data available.")
        return {}

    logger.info("Running %d incidents across %d experiments", len(trace_avail), len(configs_to_run))

    # Build a separate runner per experiment since Exp 1 doesn't use graph context
    results: dict[str, pd.DataFrame] = {}
    for cfg in configs_to_run:
        logger.info("Starting experiment: %s", cfg.name)

        # For Exp 1 (no graph, no ranking), pass dummy graph_builder but still need one
        # The runner always builds a graph. That's fine -- Exp 1 just ignores it for context.
        exp_ranker = ranker if cfg.use_ranking else None

        runner = ExperimentRunner(
            graph_builder=graph_builder,
            ranker=exp_ranker,
            explainer=explainer,
            context_builder=LLMContextBuilder(token_budget=cfg.token_budget),
            loader=loader,
            config=config,
        )
        results[cfg.name] = runner.run_experiment(cfg, trace_avail)

        n_valid = results[cfg.name]["valid"].sum() if "valid" in results[cfg.name].columns else 0
        logger.info(
            "  %s: %d incidents, %d valid responses",
            cfg.name, len(results[cfg.name]), n_valid,
        )

    return results


def _step_export_results(
    all_results: dict[str, pd.DataFrame],
    config: Config, args: argparse.Namespace,
) -> None:
    logger.info("=" * 60)
    logger.info("STEP 4: Computing metrics and exporting results")
    logger.info("=" * 60)

    if not all_results:
        logger.warning("No results to report.")
        return

    if args.output:
        out = Path(args.output)
        output_dir = out if out.suffix == "" else out.parent / "results"
    else:
        output_dir = Path(config.paths.output_root) / "results"

    logger.info("Computing summary metrics...")
    summary = ResultReporter.compute_summary(all_results)

    if summary.empty:
        logger.warning("Summary table is empty.")
        return

    logger.info("\n" + "=" * 60)
    logger.info("EXPERIMENT RESULTS")
    logger.info("=" * 60)
    for _, row in summary.iterrows():
        logger.info(
            "  %s: Acc=%.3f, SBERT=%.3f, RCC=%.3f, Lat=%.0fms, Tokens=%.0f, Valid=%.3f (N=%d)",
            row.get("Experiment", ""),
            row.get("Accuracy", 0), row.get("SBERT", 0), row.get("RCC", 0),
            row.get("Mean_Lat_ms", 0), row.get("Mean_Tokens", 0),
            row.get("Valid_Rate", 0), row.get("N", 0),
        )

    ResultReporter.export(summary, output_dir)
    logger.info("Results exported to: %s", output_dir)
    logger.info("  CSV:  %s", output_dir / "summary.csv")
    logger.info("  LaTeX: %s", output_dir / "summary.tex")

    # Save per-incident results if tagged
    tag = args.tag or "default"
    for exp_name, df in all_results.items():
        per_path = output_dir / f"per_incident_{tag}_{exp_name}.csv"
        df.to_csv(per_path, index=False)
        logger.info("  Per-incident: %s", per_path.name)


def _step_statistical_tests(
    all_results: dict[str, pd.DataFrame],
    config: Config, args: argparse.Namespace,
) -> None:
    logger.info("=" * 60)
    logger.info("STEP 5: Statistical significance testing")
    logger.info("=" * 60)

    if len(all_results) < 2:
        logger.warning("Need at least 2 experiments for statistical tests.")
        return

    stats_df = run_statistical_tests(all_results)

    if args.output:
        out = Path(args.output)
        output_dir = out if out.suffix == "" else out.parent / "results"
    else:
        output_dir = Path(config.paths.output_root) / "results"

    stats_df.to_csv(output_dir / "statistical_tests.csv", index=False)

    n_sig = int(stats_df["significant"].sum()) if "significant" in stats_df.columns else 0
    logger.info(
        "Statistical tests: %d/%d significant (p<0.05 after Holm-Bonferroni)",
        n_sig, len(stats_df),
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    try:
        config = Config.from_yaml(args.config)
    except Exception as e:
        logger.error("Failed to load config from %s: %s", args.config, e)
        return 1

    if args.dataset_root:
        config.paths.dataset_root = args.dataset_root
    if args.cloudbeds:
        config.preprocessing.cloudbeds = args.cloudbeds

    # Step 1: Build dataset
    try:
        dataset_path = _step_build_dataset(config, args)
    except Exception as e:
        logger.exception("Dataset building failed: %s", e)
        return 1

    # Step 2: Train model
    try:
        ranker, _ = _step_train_model(config, args, dataset_path)
    except Exception as e:
        logger.warning("Model training failed: %s. Experiments will proceed without ranking.", e)
        ranker = None

    # Step 3: Run experiments
    try:
        all_results = _step_run_experiments(config, args, ranker)
    except Exception as e:
        logger.exception("Experiment run failed: %s", e)
        return 1

    # Step 4: Export results
    try:
        _step_export_results(all_results, config, args)
    except Exception as e:
        logger.exception("Result export failed: %s", e)
        return 1

    # Step 5: Statistical testing
    try:
        _step_statistical_tests(all_results, config, args)
    except Exception as e:
        logger.warning("Statistical testing failed (non-fatal): %s", e)

    logger.info("=" * 60)
    logger.info("All experiments completed successfully.")
    logger.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
