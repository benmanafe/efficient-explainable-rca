#!/usr/bin/env python3
"""Evaluate the trained ranking model and export metrics + figures.

Usage:
    python -m scripts.evaluate_model
    python -m scripts.evaluate_model --dataset output/datasets/training_dataset.csv
    python -m scripts.evaluate_model --no-plots
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.config import Config
from src.ranking.evaluate import RankingEvaluator
from src.ranking.features import (
    get_feature_columns,
    split_features_labels,
)
from src.ranking.ranker import EvidenceRanker
from src.utils.io_utils import ensure_dir
from src.utils.log_utils import setup_logger
from src.visualization.ranking_viz import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_pr_curve,
    plot_roc_curve,
    plot_shap_summary,
)

logger = setup_logger("evaluate_model", level="INFO")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the trained ranking model",
    )
    parser.add_argument(
        "--config", type=Path, default=Path("config.yaml"),
        help="Path to config.yaml",
    )
    parser.add_argument(
        "--dataset", type=Path, default=None,
        help="Path to training_dataset.csv (default: {output_root}/datasets/training_dataset.csv)",
    )
    parser.add_argument(
        "--model-dir", type=Path, default=None,
        help="Override model directory (default: {output_root}/models)",
    )
    parser.add_argument(
        "--output", type=Path, default=None,
        help="Override output directory",
    )
    parser.add_argument(
        "--no-plots", action="store_true", default=False,
        help="Skip generating plots (metrics only)",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    try:
        config = Config.from_yaml(args.config)
    except Exception as e:
        logger.error("Failed to load config: %s", e)
        return 1

    output_root = Path(args.output) if args.output else Path(config.paths.output_root)

    dataset_path = (
        Path(args.dataset)
        if args.dataset
        else output_root / "datasets" / "training_dataset.csv"
    )
    models_dir = (
        Path(args.model_dir)
        if args.model_dir
        else output_root / "models"
    )

    model_path = models_dir / "evidence_ranker.joblib"
    scaler_path = models_dir / "feature_scaler.joblib"

    # --- Load dataset ---
    logger.info("Loading dataset from: %s", dataset_path)
    if not dataset_path.exists():
        logger.error("Dataset not found at %s", dataset_path)
        return 1
    df = pd.read_csv(dataset_path)
    logger.info(
        "Dataset: %d rows, %d incidents, %d features, positive ratio=%.4f",
        len(df), df["incident_id"].nunique(), len(get_feature_columns(df)),
        df["is_root_cause"].mean(),
    )

    # --- Load model ---
    logger.info("Loading model from: %s", model_path)
    if not model_path.exists() or not scaler_path.exists():
        logger.error("Model files not found in %s", models_dir)
        return 1

    ranker = EvidenceRanker(model_path, scaler_path)
    pipeline = ranker._pipeline
    model = ranker._model

    # --- Transform features and predict ---
    logger.info("Running inference on all nodes...")
    X, y_true = split_features_labels(df)
    X_t = pipeline.transform(X)
    y_prob = model.predict_proba(X_t)[:, 1]
    y_pred = model.predict(X_t)

    # --- Per-incident ranking metrics ---
    logger.info("Computing per-incident ranking metrics...")
    df_result = df[["incident_id", "cloudbed", "node_id", "is_root_cause"]].copy()
    df_result["predicted_prob"] = y_prob
    df_result["predicted_label"] = y_pred

    all_predictions: list[list[tuple[str, float]]] = []
    all_ground_truths: list[list[str]] = []

    per_incident_rows: list[dict] = []
    for inc_id, group in df_result.groupby("incident_id"):
        ranked = sorted(
            zip(group["node_id"], group["predicted_prob"]),
            key=lambda x: x[1], reverse=True,
        )
        gt_nodes = group[group["is_root_cause"] == 1]["node_id"].tolist()

        all_predictions.append(ranked)
        all_ground_truths.append(gt_nodes)

        top3 = [nid for nid, _ in ranked[:3]]
        hit = any(g in gt_nodes for g in gt_nodes if g in top3)
        per_incident_rows.append({
            "incident_id": inc_id,
            "cloudbed": group["cloudbed"].iloc[0],
            "top_1": ranked[0][0] if ranked else "",
            "top_1_prob": round(ranked[0][1], 4) if ranked else 0.0,
            "top_3": ", ".join(top3),
            "ground_truth": ", ".join(gt_nodes),
            "hit_at_3": 1 if hit else 0,
            "n_nodes": len(group),
        })

    ranking_results = RankingEvaluator.evaluate_incidents(
        all_predictions, all_ground_truths, ks=[1, 3, 5],
    )

    # --- Node-level classification metrics ---
    logger.info("Computing node-level classification metrics...")
    clf_report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)

    roc_auc = roc_auc_score(y_true, y_prob) if len(set(y_true)) > 1 else 0.0

    # --- Save per-incident predictions ---
    results_dir = output_root / "results"
    ensure_dir(results_dir)
    pred_path = results_dir / "per_incident_predictions.csv"
    pd.DataFrame(per_incident_rows).to_csv(pred_path, index=False)
    logger.info("Per-incident predictions saved to: %s", pred_path)

    # --- Print summary ---
    logger.info("=" * 60)
    logger.info("RANKING METRICS")
    logger.info("=" * 60)
    logger.info("  Top-1 Accuracy:  %.4f", ranking_results["top_1_accuracy"])
    logger.info("  Top-3 Accuracy:  %.4f", ranking_results["top_3_accuracy"])
    logger.info("  Top-5 Accuracy:  %.4f", ranking_results["top_5_accuracy"])
    logger.info("  MRR:             %.4f", ranking_results["mrr"])
    logger.info("  Incidents:       %d", ranking_results["n_incidents"])

    logger.info("")
    logger.info("=" * 60)
    logger.info("NODE-LEVEL CLASSIFICATION")
    logger.info("=" * 60)
    logger.info("  ROC-AUC:         %.4f", roc_auc)
    logger.info("  Precision:       %.4f", clf_report["1"]["precision"])
    logger.info("  Recall:          %.4f", clf_report["1"]["recall"])
    logger.info("  F1:              %.4f", clf_report["1"]["f1-score"])
    logger.info("  Accuracy:        %.4f", clf_report["accuracy"])

    logger.info("")
    counts = pd.Series(y_pred).value_counts()
    logger.info("  Predicted negatives: %d", counts.get(0, 0))
    logger.info("  Predicted positives: %d", counts.get(1, 0))
    logger.info("  Actual positives:    %d", y_true.sum())

    # --- Save evaluation CSV ---
    metrics_path = results_dir / "evaluation_metrics.csv"
    metrics_df = pd.DataFrame([{
        **ranking_results,
        "roc_auc": round(roc_auc, 4),
        "precision": round(clf_report["1"]["precision"], 4),
        "recall": round(clf_report["1"]["recall"], 4),
        "f1": round(clf_report["1"]["f1-score"], 4),
        "accuracy": round(clf_report["accuracy"], 4),
        "n_train": len(df),
    }])
    metrics_df.to_csv(metrics_path, index=False)
    logger.info("Evaluation metrics saved to: %s", metrics_path)

    # --- Save feature importance CSV (with metrics) ---
    imp_path = models_dir / "feature_importance.csv"
    if imp_path.exists():
        imp_df = pd.read_csv(imp_path)
        logger.info("Feature importance loaded: %d features", len(imp_df))
        logger.info("  Top 5 features:")
        for _, row in imp_df.head(5).iterrows():
            logger.info("    %s: %.4f", row["feature"], row["importance"])

    # --- Generate plots (optional) ---
    if not args.no_plots:
        figs_dir = output_root / "figures" / "evaluation"
        ensure_dir(figs_dir)
        logger.info("Generating plots in: %s", figs_dir)

        # Confusion matrix
        cm_labels = ["Normal", "Root Cause"]
        plot_confusion_matrix(
            cm, cm_labels,
            output_path=figs_dir / "confusion_matrix.png",
        )
        logger.info("  confusion_matrix.png saved")

        # ROC curve
        if len(set(y_true)) > 1:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            plot_roc_curve(
                fpr, tpr, roc_auc,
                output_path=figs_dir / "roc_curve.png",
            )
            logger.info("  roc_curve.png saved")

        # PR curve
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        from sklearn.metrics import average_precision_score
        avg_precision = average_precision_score(y_true, y_prob)
        plot_pr_curve(
            precision, recall, avg_precision,
            output_path=figs_dir / "pr_curve.png",
        )
        logger.info("  pr_curve.png saved")

        # Feature importance
        if imp_path.exists():
            feature_names = imp_df["feature"].tolist()
            importances = imp_df["importance"].values
            plot_feature_importance(
                feature_names, importances,
                output_path=figs_dir / "feature_importance.png",
                top_n=20,
            )
            logger.info("  feature_importance.png saved")

        # SHAP summary (for tree-based models)
        shap_path = models_dir / "shap_explainer.joblib"
        if shap_path.exists():
            try:
                import shap as _shap
                explainer = _shap.TreeExplainer(model)
                test_sample = X_t[:min(1000, len(X_t))]
                shap_vals = explainer.shap_values(test_sample)
                if isinstance(shap_vals, list):
                    shap_vals = shap_vals[1]
                elif hasattr(shap_vals, "ndim") and shap_vals.ndim == 3:
                    shap_vals = shap_vals[:, :, 1]
                plot_shap_summary(
                    shap_vals, feature_names,
                    output_path=figs_dir / "shap_summary.png",
                )
                logger.info("  shap_summary.png saved")
            except Exception as e:
                logger.warning("Failed to generate SHAP summary: %s", e)

    logger.info("=" * 60)
    logger.info("Evaluation complete.")
    logger.info("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
