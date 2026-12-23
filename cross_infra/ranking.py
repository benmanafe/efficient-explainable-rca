from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from cross_infra.config import (
    CROSS_DIR,
    EXISTING_MODELS_DIR,
    EXISTING_RESULTS_DIR,
    FOLDS,
    MODEL_TYPE,
    fold_config,
)
from src.config import Config
from src.ranking.evaluate import RankingEvaluator
from src.ranking.features import split_features_labels
from src.ranking.train import RankerTrainer
from src.utils.io_utils import ensure_dir

TOP_K = [1, 3, 5]
SHAP_NODE_K = 5
SHAP_FEATURE_K = 5


def write_json(path: str | Path, payload: Any) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)


def pipeline_feature_names(pipeline: Any) -> list[str]:
    ct = pipeline.named_steps.get("preprocessor")
    if ct is None:
        return []
    names: list[str] = []
    for name, transformer, columns in ct.transformers_:
        if name == "numeric":
            names.extend(list(columns))
        elif name == "categorical":
            try:
                names.extend(transformer.get_feature_names_out(columns).tolist())
            except Exception:
                names.extend([str(c) for c in columns])
    return names


def extract_shap_values(explainer: Any, X: np.ndarray) -> np.ndarray:
    raw = explainer.shap_values(X)
    if isinstance(raw, list):
        values = np.asarray(raw[1])
    elif isinstance(raw, np.ndarray) and raw.ndim == 3:
        values = raw[:, :, 1]
    else:
        values = np.asarray(raw)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    return values


def rank_nodes(rank_df: pd.DataFrame, probs: np.ndarray) -> pd.DataFrame:
    ordered_rows: list[dict[str, Any]] = []
    for incident_id, group in rank_df.groupby("incident_id", sort=False):
        positions = group.index.to_numpy()
        local_order = positions[np.argsort(-probs[positions], kind="stable")]
        for rank_position, row_position in enumerate(local_order, start=1):
            row = rank_df.iloc[row_position]
            ordered_rows.append({
                "incident_id": incident_id,
                "cloudbed": row["cloudbed"],
                "node_id": row["node_id"],
                "is_root_cause": int(row["is_root_cause"]),
                "predicted_prob": float(probs[row_position]),
                "rank": rank_position,
                "predicted_label": int(float(probs[row_position]) >= float(row["threshold"])),
                "threshold": float(row["threshold"]),
            })
    return pd.DataFrame(ordered_rows)


def per_incident_summary(rankings: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for incident_id, group in rankings.groupby("incident_id", sort=False):
        group = group.sort_values("rank")
        ranked_nodes = group["node_id"].tolist()
        ground_truth = group.loc[group["is_root_cause"] == 1, "node_id"].tolist()
        top_nodes = {k: ranked_nodes[:k] for k in TOP_K}

        hit_flags = {
            k: int(any(node in top_nodes[k] for node in ground_truth))
            for k in TOP_K
        }

        reciprocal_ranks: list[float] = []
        for node in ground_truth:
            if node in ranked_nodes:
                reciprocal_ranks.append(1.0 / (ranked_nodes.index(node) + 1))
            else:
                reciprocal_ranks.append(0.0)

        found_ranks = [
            ranked_nodes.index(node) + 1
            for node in ground_truth
            if node in ranked_nodes
        ]
        first_relevant_rank = min(found_ranks) if found_ranks else None

        rows.append({
            "incident_id": incident_id,
            "cloudbed": group["cloudbed"].iloc[0],
            "n_nodes": len(group),
            "top_1": ranked_nodes[0] if ranked_nodes else "",
            "top_1_prob": float(group["predicted_prob"].iloc[0]) if len(group) else 0.0,
            "top_3": ", ".join(ranked_nodes[:3]),
            "top_5": ", ".join(ranked_nodes[:5]),
            "ground_truth": ", ".join(ground_truth),
            "has_ground_truth": int(bool(ground_truth)),
            "hit_at_1": hit_flags[1],
            "hit_at_3": hit_flags[3],
            "hit_at_5": hit_flags[5],
            "first_relevant_rank": first_relevant_rank,
            "mrr_existing": (
                float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0
            ),
            "mrr_first_relevant": (
                1.0 / first_relevant_rank if first_relevant_rank else 0.0
            ),
            "threshold": float(group["threshold"].iloc[0]),
        })
    return pd.DataFrame(rows)


def node_metrics(rankings: pd.DataFrame) -> dict[str, Any]:
    y_true = rankings["is_root_cause"].astype(int).to_numpy()
    y_prob = rankings["predicted_prob"].astype(float).to_numpy()
    y_pred = rankings["predicted_label"].astype(int).to_numpy()
    has_two_classes = len(set(y_true)) > 1
    has_two_probs = len(set(y_prob)) > 1
    auc = (
        float(roc_auc_score(y_true, y_prob))
        if has_two_classes and has_two_probs
        else None
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "n_nodes": int(len(rankings)),
        "n_incidents": int(rankings["incident_id"].nunique()),
        "n_positive_nodes": int(y_true.sum()),
        "roc_auc": round(auc, 6) if auc is not None else None,
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "n_predicted_positive": int(y_pred.sum()),
    }


def ranking_metrics(per_incident: pd.DataFrame, rankings: pd.DataFrame) -> dict[str, Any]:
    metrics: dict[str, Any] = {}
    for k in TOP_K:
        metrics[f"top_{k}_accuracy"] = round(float(per_incident[f"hit_at_{k}"].mean()), 6)
        metrics[f"top_{k}_hits"] = int(per_incident[f"hit_at_{k}"].sum())
    metrics["mrr"] = round(float(per_incident["mrr_existing"].mean()), 6)
    metrics["mrr_first_relevant"] = round(float(per_incident["mrr_first_relevant"].mean()), 6)
    metrics["n_incidents"] = int(len(per_incident))
    metrics["n_incidents_with_ground_truth"] = int(per_incident["has_ground_truth"].sum())
    metrics.update(node_metrics(rankings))
    return metrics


def _check_split(
    df: pd.DataFrame,
    fold: str,
    train_cloudbed: str,
    rank_cloudbed: str,
) -> dict[str, Any]:
    train_df = df[df["cloudbed"] == train_cloudbed]
    rank_df = df[df["cloudbed"] == rank_cloudbed]
    train_incidents = sorted(train_df["incident_id"].unique().tolist())
    rank_incidents = sorted(rank_df["incident_id"].unique().tolist())
    incident_overlap = sorted(set(train_incidents) & set(rank_incidents))
    train_keys = set(zip(train_df["incident_id"], train_df["node_id"]))
    rank_keys = set(zip(rank_df["incident_id"], rank_df["node_id"]))
    node_overlap = sorted(train_keys & rank_keys)
    return {
        "fold": fold,
        "train_cloudbed": train_cloudbed,
        "rank_cloudbed": rank_cloudbed,
        "train_incidents": train_incidents,
        "rank_incidents": rank_incidents,
        "n_train_incidents": len(train_incidents),
        "n_rank_incidents": len(rank_incidents),
        "n_train_node_rows": int(len(train_df)),
        "n_rank_node_rows": int(len(rank_df)),
        "n_combined_node_rows": int(len(train_df) + len(rank_df)),
        "incident_overlap": incident_overlap,
        "node_row_overlap": [list(x) for x in node_overlap],
        "incident_overlap_count": len(incident_overlap),
        "node_row_overlap_count": len(node_overlap),
        "passed": len(incident_overlap) == 0 and len(node_overlap) == 0,
    }


def _reproduction_check_fold_a(
    model: Any,
    pipeline: Any,
    threshold: float,
    rank_df: pd.DataFrame,
) -> dict[str, Any]:
    existing_model_path = EXISTING_MODELS_DIR / "evidence_ranker.joblib"
    existing_scaler_path = EXISTING_MODELS_DIR / "feature_scaler.joblib"
    existing_threshold_path = EXISTING_MODELS_DIR / "decision_threshold.txt"
    payload: dict[str, Any] = {
        "existing_model_present": existing_model_path.exists(),
        "existing_scaler_present": existing_scaler_path.exists(),
    }
    if not existing_model_path.exists() or not existing_scaler_path.exists():
        payload["reproduced"] = False
        payload["reason"] = "Existing model artifacts not found"
        return payload

    existing_model = joblib.load(existing_model_path)
    existing_pipeline = joblib.load(existing_scaler_path)
    existing_threshold = float(existing_threshold_path.read_text().strip())
    payload["existing_threshold"] = existing_threshold
    payload["new_threshold"] = threshold

    X, _ = split_features_labels(rank_df)
    existing_probs = existing_model.predict_proba(existing_pipeline.transform(X))[:, 1]
    new_probs = model.predict_proba(pipeline.transform(X))[:, 1]
    diff = np.abs(existing_probs - new_probs)

    same_order = True
    for incident_id, group in rank_df.groupby("incident_id", sort=False):
        positions = group.index.to_numpy()
        existing_order = positions[np.argsort(-existing_probs[positions], kind="stable")]
        new_order = positions[np.argsort(-new_probs[positions], kind="stable")]
        if not np.array_equal(existing_order, new_order):
            same_order = False
            break

    existing_predictions_path = EXISTING_RESULTS_DIR / "per_incident_predictions.csv"
    top1_same = None
    top3_same = None
    compared_incidents = None
    if existing_predictions_path.exists():
        existing_predictions = pd.read_csv(existing_predictions_path)
        existing_predictions = existing_predictions[
            existing_predictions["cloudbed"] == FOLDS["A"]["rank"]
        ]
        new_rows: list[tuple[str, str, str]] = []
        for incident_id, group in rank_df.groupby("incident_id", sort=False):
            positions = group.index.to_numpy()
            order = positions[np.argsort(-new_probs[positions], kind="stable")]
            nodes = rank_df.iloc[order]["node_id"].tolist()
            new_rows.append((incident_id, nodes[0], ", ".join(nodes[:3])))
        new_summary = pd.DataFrame(
            new_rows, columns=["incident_id", "top_1_new", "top_3_new"]
        )
        merged = new_summary.merge(
            existing_predictions[["incident_id", "top_1", "top_3"]],
            on="incident_id",
            how="inner",
        )
        compared_incidents = len(merged)
        top1_same = int((merged["top_1_new"] == merged["top_1"]).sum())
        top3_same = int((merged["top_3_new"] == merged["top_3"]).sum())

    payload.update({
        "compared_incidents": compared_incidents,
        "identical_full_ranking_order": bool(same_order),
        "max_abs_probability_difference": float(diff.max()),
        "mean_abs_probability_difference": float(diff.mean()),
        "top1_same_count": top1_same,
        "top3_same_count": top3_same,
        "same_params": existing_model.get_params() == model.get_params(),
        "reproduced": bool(
            same_order
            and float(diff.max()) < 1e-12
            and abs(existing_threshold - threshold) < 1e-12
            and top1_same == compared_incidents
            and top3_same == compared_incidents
        ),
    })
    return payload


def save_shap_evidence(
    explainer: Any,
    X_transformed: np.ndarray,
    rank_df: pd.DataFrame,
    rankings: pd.DataFrame,
    feature_names: list[str],
    fold_dir: Path,
) -> None:
    shap_values = extract_shap_values(explainer, X_transformed)
    if shap_values.shape[1] != len(feature_names):
        feature_names = [f"feature_{i}" for i in range(shap_values.shape[1])]

    global_importance = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": global_importance,
    }).sort_values("mean_abs_shap", ascending=False)
    importance_df.to_csv(fold_dir / "shap_feature_importance.csv", index=False)

    probability_by_incident_node = {
        (row["incident_id"], row["node_id"]): row["predicted_prob"]
        for _, row in rankings.iterrows()
    }
    position_by_incident_node = {
        (row["incident_id"], row["node_id"]): idx
        for idx, row in rank_df.reset_index(drop=True).iterrows()
    }

    rows: list[dict[str, Any]] = []
    top_nodes = rankings[rankings["rank"] <= SHAP_NODE_K]
    for _, node_row in top_nodes.iterrows():
        key = (node_row["incident_id"], node_row["node_id"])
        position = position_by_incident_node.get(key)
        if position is None:
            continue
        values = shap_values[position]
        order = np.argsort(-np.abs(values))[:SHAP_FEATURE_K]
        for feature_rank, feature_index in enumerate(order, start=1):
            rows.append({
                "incident_id": node_row["incident_id"],
                "cloudbed": node_row["cloudbed"],
                "node_id": node_row["node_id"],
                "node_rank": int(node_row["rank"]),
                "node_probability": float(node_row["predicted_prob"]),
                "feature_rank": feature_rank,
                "feature": feature_names[int(feature_index)],
                "shap_value": float(values[int(feature_index)]),
                "abs_shap_value": float(abs(values[int(feature_index)])),
            })
    pd.DataFrame(rows).to_csv(fold_dir / "shap_top_nodes.csv", index=False)


def train_and_rank_fold(
    df: pd.DataFrame,
    fold: str,
    base_config: Config,
) -> dict[str, Any]:
    fold_dir = CROSS_DIR / f"fold_{fold}"
    ensure_dir(fold_dir)
    train_cloudbed = FOLDS[fold]["train"]
    rank_cloudbed = FOLDS[fold]["rank"]

    split_check = _check_split(df, fold, train_cloudbed, rank_cloudbed)
    write_json(fold_dir / "split_incidents.json", split_check)
    if not split_check["passed"]:
        raise RuntimeError(f"Split check failed for fold {fold}")

    cfg = fold_config(base_config, fold)
    trainer = RankerTrainer(
        cfg,
        model_type=MODEL_TYPE,
        tune=True,
        drop_zero_importance=True,
    )
    model, pipeline, _ = trainer.train(df)
    threshold_path = Path(cfg.paths.output_root) / "models" / "decision_threshold.txt"
    threshold = float(threshold_path.read_text().strip())

    rank_df = df[df["cloudbed"] == rank_cloudbed].reset_index(drop=True)
    X, _ = split_features_labels(rank_df)
    X_transformed = pipeline.transform(X)
    probs = model.predict_proba(X_transformed)[:, 1]

    rank_input = rank_df.copy()
    rank_input["threshold"] = threshold
    rankings = rank_nodes(rank_input, probs)

    feature_names = pipeline_feature_names(pipeline)
    explainer = shap.TreeExplainer(model)
    save_shap_evidence(
        explainer, X_transformed, rank_df, rankings, feature_names, fold_dir
    )

    per_incident = per_incident_summary(rankings)
    metrics = ranking_metrics(per_incident, rankings)
    metrics["fold"] = fold
    metrics["train_cloudbed"] = train_cloudbed
    metrics["rank_cloudbed"] = rank_cloudbed
    metrics["decision_threshold"] = threshold
    metrics["n_features_used"] = int(len(feature_names))
    metrics["n_incidents_without_ground_truth"] = int(
        (per_incident["has_ground_truth"] == 0).sum()
    )

    rankings.to_csv(fold_dir / "rankings.csv", index=False)
    per_incident.to_csv(fold_dir / "per_incident.csv", index=False)
    write_json(fold_dir / "metrics.json", metrics)

    reproduction = None
    if fold == "A":
        reproduction = _reproduction_check_fold_a(
            model, pipeline, threshold, rank_df
        )
        write_json(fold_dir / "reproduction_check.json", reproduction)

    return {
        "fold": fold,
        "rankings": rankings,
        "per_incident": per_incident,
        "metrics": metrics,
        "split_check": split_check,
        "reproduction": reproduction,
        "threshold": threshold,
        "feature_names": feature_names,
    }


def pool_folds(results: dict[str, dict[str, Any]], df: pd.DataFrame) -> dict[str, Any]:
    ensure_dir(CROSS_DIR)
    pooled = pd.concat(
        [results["A"]["rankings"], results["B"]["rankings"]],
        ignore_index=True,
    )
    pooled["model_fold"] = np.where(
        pooled["cloudbed"] == FOLDS["A"]["rank"], "A", "B"
    )

    pooled_incidents = pooled["incident_id"].nunique()
    pooled_rows = len(pooled)
    duplicate_nodes = int(
        pooled.duplicated(subset=["incident_id", "node_id"]).sum()
    )
    incident_fold_counts = (
        pooled.groupby("incident_id")["model_fold"].nunique().to_dict()
    )
    multi_fold_incidents = sorted(
        incident_id
        for incident_id, count in incident_fold_counts.items()
        if count != 1
    )

    expected_incidents = int(df["incident_id"].nunique())
    expected_rows = int(len(df))
    checks = {
        "n_incidents": int(pooled_incidents),
        "expected_incidents": expected_incidents,
        "n_node_rows": int(pooled_rows),
        "expected_node_rows": expected_rows,
        "duplicate_incident_node_rows": duplicate_nodes,
        "incidents_assigned_to_multiple_folds": multi_fold_incidents,
        "passed": bool(
            pooled_incidents == expected_incidents
            and pooled_rows == expected_rows
            and duplicate_nodes == 0
            and len(multi_fold_incidents) == 0
        ),
    }

    pooled = pooled.sort_values(
        ["incident_id", "rank"], kind="stable"
    ).reset_index(drop=True)
    pooled.to_csv(CROSS_DIR / "pooled_rankings.csv", index=False)

    pooled_per_incident = per_incident_summary(pooled)
    pooled_per_incident["model_fold"] = np.where(
        pooled_per_incident["cloudbed"] == FOLDS["A"]["rank"], "A", "B"
    )
    pooled_per_incident.to_csv(CROSS_DIR / "pooled_per_incident.csv", index=False)

    pooled_metrics = ranking_metrics(pooled_per_incident, pooled)
    pooled_metrics["n_incidents_without_ground_truth"] = int(
        (pooled_per_incident["has_ground_truth"] == 0).sum()
    )
    write_json(CROSS_DIR / "pooled_metrics.json", pooled_metrics)

    metric_rows: list[dict[str, Any]] = []
    for label, metrics in [
        ("pooled", pooled_metrics),
        ("fold_A", results["A"]["metrics"]),
        ("fold_B", results["B"]["metrics"]),
    ]:
        metric_rows.append({"scope": label, **metrics})
    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(CROSS_DIR / "ranking_metrics.csv", index=False)

    splits = {
        "fold_A": results["A"]["split_check"],
        "fold_B": results["B"]["split_check"],
        "pooled_check": checks,
        "fold_A_reproduction": results["A"]["reproduction"],
    }
    write_json(CROSS_DIR / "splits_and_checks.json", splits)

    return {
        "pooled_rankings": pooled,
        "pooled_per_incident": pooled_per_incident,
        "pooled_metrics": pooled_metrics,
        "checks": checks,
        "metrics_df": metrics_df,
        "splits": splits,
    }


def run_ranking(df: pd.DataFrame, base_config: Config) -> dict[str, Any]:
    results = {
        fold: train_and_rank_fold(df, fold, base_config)
        for fold in ["A", "B"]
    }
    pooled = pool_folds(results, df)
    return {"folds": results, **pooled}
