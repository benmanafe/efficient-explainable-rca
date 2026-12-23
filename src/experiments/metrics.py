from __future__ import annotations

import ast
from typing import Any

import numpy as np
import pandas as pd

from src.utils.matching import any_component_match


def compute_accuracy(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    matches = 0
    total = 0
    for _, row in df.iterrows():
        predicted = str(row.get("predicted_component", "")).strip().lower()
        gt_raw = row.get("ground_truth_components", [])
        gt_raw = _parse_list_field(gt_raw)
        if not predicted or not gt_raw:
            continue
        total += 1
        if any_component_match(predicted, gt_raw):
            matches += 1
    return round(matches / total, 4) if total > 0 else 0.0


def _parse_list_field(val: Any) -> list:
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        try:
            return ast.literal_eval(val)
        except Exception:
            return [val]
    return [val]


def compute_sbert_similarity(df: pd.DataFrame) -> float:
    try:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    except Exception:
        return _fallback_text_overlap(df)

    explanations = df["explanation"].dropna().tolist()
    if not explanations:
        return 0.0

    reference = _build_reference_explanations(df)
    if not reference:
        return 0.0

    emb_pred = model.encode(explanations, normalize_embeddings=True)
    emb_ref = model.encode(reference, normalize_embeddings=True)
    similarities = np.sum(emb_pred * emb_ref, axis=1)
    return round(float(np.mean(similarities)), 4)


def _fallback_text_overlap(df: pd.DataFrame) -> float:
    scores = []
    for _, row in df.iterrows():
        pred = str(row.get("explanation", "")).strip().lower()
        gt_components = row.get("ground_truth_components", [])
        gt_reasons = row.get("ground_truth_reasons", [])
        ref_text = " ".join(
            [str(c) for c in (gt_components if isinstance(gt_components, list) else [gt_components])]
            + [str(r) for r in (gt_reasons if isinstance(gt_reasons, list) else [gt_reasons])]
        ).lower()
        if not pred or not ref_text:
            continue
        pred_words = set(pred.split())
        ref_words = set(ref_text.split())
        if not pred_words or not ref_words:
            continue
        overlap = len(pred_words & ref_words) / len(pred_words | ref_words)
        scores.append(overlap)
    return round(float(np.mean(scores)), 4) if scores else 0.0


def _build_reference_explanations(df: pd.DataFrame) -> list[str]:
    refs: list[str] = []
    for _, row in df.iterrows():
        gt_components = row.get("ground_truth_components", [])
        gt_reasons = row.get("ground_truth_reasons", [])
        gt_components = _parse_list_field(gt_components)
        gt_reasons = _parse_list_field(gt_reasons)
        ref = (
            f"The root cause is {', '.join(str(c) for c in gt_components)} "
            f"due to {', '.join(str(r) for r in gt_reasons)}."
        )
        refs.append(ref)
    return refs


def compute_rcc(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    comp_scores = []
    time_scores = []
    reason_scores = []
    for _, row in df.iterrows():
        comp_scores.append(_component_match(row))
        time_scores.append(_time_match(row))
        reason_scores.append(_reason_match(row))
    comp_acc = float(np.mean(comp_scores)) if comp_scores else 0.0
    time_acc = float(np.mean(time_scores)) if time_scores else 0.0
    reason_acc = float(np.mean(reason_scores)) if reason_scores else 0.0
    return round(0.5 * comp_acc + 0.3 * time_acc + 0.2 * reason_acc, 4)


def _component_match(row: pd.Series) -> float:
    predicted = str(row.get("predicted_component", "")).strip().lower()
    gt_raw = row.get("ground_truth_components", [])
    gt_raw = _parse_list_field(gt_raw)
    if not predicted or not gt_raw:
        return 0.0
    return 1.0 if any_component_match(predicted, gt_raw) else 0.0


def _time_match(row: pd.Series) -> float:
    from src.utils.time_utils import datetime_to_epoch

    predicted = str(row.get("predicted_timestamp", "")).strip()
    gt_raw = row.get("ground_truth_timestamps", [])
    gt_raw = _parse_list_field(gt_raw)
    if not predicted or not gt_raw:
        return 0.0
    try:
        pred_epoch = datetime_to_epoch(predicted)
    except (ValueError, OSError):
        return 0.0
    gt_epochs = [int(t) for t in gt_raw]
    return 1.0 if any(abs(pred_epoch - gt) <= 60 for gt in gt_epochs) else 0.0


def _reason_match(row: pd.Series) -> float:
    predicted = str(row.get("predicted_reason", "")).strip().lower()
    gt_raw = row.get("ground_truth_reasons", [])
    gt_raw = _parse_list_field(gt_raw)
    if not predicted or not gt_raw:
        return 0.0
    return 1.0 if any_component_match(predicted, gt_raw) else 0.0


def compute_latency_stats(df: pd.DataFrame) -> dict[str, float]:
    vals = df["latency_ms"].dropna().tolist()
    if not vals:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
    }


def compute_context_stats(df: pd.DataFrame) -> dict[str, float]:
    vals = df["tokens_used"].dropna().tolist()
    if not vals:
        return {"mean_tokens": 0.0, "median_tokens": 0.0}
    arr = np.array(vals, dtype=np.float64)
    return {
        "mean_tokens": round(float(np.mean(arr)), 1),
        "median_tokens": round(float(np.median(arr)), 1),
    }


def compute_valid_rate(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    valid_count = df["valid"].sum() if df["valid"].dtype in (int, float, bool) else df["valid"].astype(int).sum()
    return round(valid_count / len(df), 4)
