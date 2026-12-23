#!/usr/bin/env python3
"""Train the evidence ranking model on the built dataset.

Usage:
    python -m scripts.train_model --config config.yaml
    python -m scripts.train_model --dataset output/datasets/training_dataset.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src.config import Config
from src.ranking.train import RankerTrainer
from src.utils.log_utils import setup_logger

logger = setup_logger("train_model", level="INFO")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the evidence ranking model",
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config.yaml"),
        help="Path to config.yaml (default: ./config.yaml)",
    )
    parser.add_argument(
        "--dataset", type=Path, default=None,
        help="Path to training_dataset.csv (overrides config output path)",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Override model output directory",
    )
    parser.add_argument(
        "--cv-folds", type=int, default=None,
        help="Override number of cross-validation folds",
    )
    parser.add_argument(
        "--test-cloudbed", type=str, default=None,
        help="Override held-out cloudbed for testing",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="Override random seed",
    )
    parser.add_argument(
        "--model-type", type=str, default="random_forest",
        choices=["logistic", "logistic_l1", "random_forest"],
        help="Model type (default: random_forest)",
    )
    parser.add_argument(
        "--tune", action="store_true", default=False,
        help="Run hyperparameter grid search before training (RF only)",
    )
    parser.add_argument(
        "--drop-zero-importance", action="store_true", default=False,
        help="Remove zero-importance features and retrain",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    try:
        config = Config.from_yaml(args.config)
        logger.info("Loaded config from %s", args.config)
    except Exception as e:
        logger.error("Failed to load config: %s", e)
        return 1

    if args.cv_folds is not None:
        config.ranking.cv_folds = args.cv_folds
    if args.test_cloudbed is not None:
        config.ranking.test_cloudbed = args.test_cloudbed
    if args.seed is not None:
        config.ranking.random_seed = args.seed
    if args.output is not None:
        config.paths.output_root = str(args.output)

    if args.dataset:
        dataset_path = args.dataset
    else:
        dataset_path = (
            Path(config.paths.output_root) / "datasets" / "training_dataset.csv"
        )

    logger.info("Loading dataset from: %s", dataset_path)
    if not dataset_path.exists():
        logger.error("Dataset file not found: %s", dataset_path)
        logger.error("Run 'python -m scripts.build_dataset' first.")
        return 1

    try:
        df = pd.read_csv(dataset_path)
    except Exception as e:
        logger.error("Failed to load dataset: %s", e)
        return 1

    logger.info(
        "Dataset: %d rows, %d columns, %d incidents, positive ratio=%.4f",
        len(df),
        len(df.columns),
        df["incident_id"].nunique(),
        df["is_root_cause"].mean(),
    )

    try:
        trainer = RankerTrainer(
            config, model_type=args.model_type,
            tune=args.tune, drop_zero_importance=args.drop_zero_importance,
        )

        if args.tune:
            logger.info("Hyperparameter tuning enabled (RF only)")

        if args.drop_zero_importance:
            logger.info("Zero-importance feature removal enabled")
        model, pipeline, metrics = trainer.train(df)

        logger.info("Training complete (%s):", args.model_type)
        cv_acc = metrics.get("cv_accuracy")
        cv_std = metrics.get("cv_accuracy_std")
        if cv_acc is not None:
            logger.info("  CV Accuracy: %.4f +/- %.4f", cv_acc, cv_std or 0)
            logger.info("  CV Precision: %s", metrics.get("cv_precision"))
            logger.info("  CV Recall: %s", metrics.get("cv_recall"))
            logger.info("  CV F1: %s", metrics.get("cv_f1"))
            logger.info("  CV ROC-AUC: %s", metrics.get("cv_roc_auc"))

        logger.info("  Test Accuracy: %s", metrics.get("test_accuracy"))
        logger.info("  Test F1: %s", metrics.get("test_f1"))
        logger.info("  Test ROC-AUC: %s", metrics.get("test_roc_auc"))
        best_t = metrics.get("best_threshold")
        if best_t is not None:
            logger.info("  Optimal threshold: %.3f", best_t)
            logger.info("  Tuned Test Accuracy: %s", metrics.get("test_accuracy_tuned"))
            logger.info("  Tuned Test Precision: %s", metrics.get("test_precision_tuned"))
            logger.info("  Tuned Test Recall: %s", metrics.get("test_recall_tuned"))
            logger.info("  Tuned Test F1: %s", metrics.get("test_f1_tuned"))
        logger.info("  Train size: %d rows", metrics.get("n_train", 0))
        logger.info("  Test size: %d rows", metrics.get("n_test", 0))
        logger.info("  Features: %d", metrics.get("n_features", 0))

        models_dir = Path(config.paths.output_root) / "models"
        logger.info("Model saved to: %s", models_dir / "evidence_ranker.joblib")
        logger.info("Scaler saved to: %s", models_dir / "feature_scaler.joblib")
        logger.info("Feature importance: %s", models_dir / "feature_importance.csv")

    except Exception as e:
        logger.exception("Training failed: %s", e)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
