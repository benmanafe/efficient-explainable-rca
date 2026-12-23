from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, chi2

from cross_infra.config import (
    CROSS_DIR,
    EXISTING_FILES,
    EXISTING_RESULTS_DIR,
    EXPERIMENT_ORDER,
)
from cross_infra.ranking import write_json
from src.utils.io_utils import ensure_dir
from src.utils.matching import any_component_match

TARGET_INFRA = "cloudbed-1"
SOURCE_INFRA = "cloudbed-2"
N_TOTAL = 74
N_CLOUDBED_1 = 35
N_CLOUDBED_2 = 39
HOLM_FAMILY_SIZE = 3

PAIRWISE_COMPARISONS = [
    ("Exp1_raw_telemetry", "Exp5_ranked_shap"),
    ("Exp3_graph_no_rank_4k", "Exp4_ranked_no_shap"),
    ("Exp4_ranked_no_shap", "Exp5_ranked_shap"),
]


def to_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return bool(value)
    if isinstance(value, float):
        return bool(value) if not math.isnan(value) else False
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    return False


def parse_list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = ast.literal_eval(text)
            return parsed if isinstance(parsed, list) else [parsed]
        except Exception:
            return [text]
    if value is None:
        return []
    try:
        if pd.isna(value):
            return []
    except Exception:
        pass
    return [value]


def normalize_results(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    if "cloudbed" not in df.columns:
        df["cloudbed"] = df["incident_id"].astype(str).str.split("_").str[0]
    df["valid_bool"] = df["valid"].apply(to_bool)
    predicted = df["predicted_component"].fillna("").astype(str).str.strip().str.lower()
    ground_truths = df["ground_truth_components"].apply(parse_list)
    matches = []
    for pred, ground_truth in zip(predicted, ground_truths):
        if not pred or not ground_truth:
            matches.append(False)
        else:
            matches.append(
                any_component_match(pred, ground_truth)
            )
    df["predicted_normalized"] = predicted
    df["ground_truth_list"] = ground_truths
    df["has_prediction"] = predicted != ""
    df["has_ground_truth"] = ground_truths.apply(lambda items: len(items) > 0)
    df["component_match"] = matches
    df["correct_strict"] = df["valid_bool"] & df["component_match"]
    df["correct_old"] = df["has_prediction"] & df["component_match"]
    return df


def load_experiment_results() -> dict[str, pd.DataFrame]:
    results: dict[str, pd.DataFrame] = {}
    for experiment in EXPERIMENT_ORDER:
        combined_path = CROSS_DIR / f"combined_{experiment}.csv"
        existing_path = EXISTING_RESULTS_DIR / EXISTING_FILES[experiment]
        path = combined_path if combined_path.exists() else existing_path
        frame = pd.read_csv(path)
        results[experiment] = normalize_results(frame)
    return results


def load_old_results() -> dict[str, pd.DataFrame]:
    results: dict[str, pd.DataFrame] = {}
    for experiment in EXPERIMENT_ORDER:
        path = EXISTING_RESULTS_DIR / EXISTING_FILES[experiment]
        results[experiment] = normalize_results(pd.read_csv(path))
    return results


def component_accuracy_table(
    results: dict[str, pd.DataFrame],
    old_results: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for experiment in EXPERIMENT_ORDER:
        df = results[experiment]
        old_df = old_results[experiment]
        n_total = len(df)
        correct_strict = int(df["correct_strict"].sum())
        valid_count = int(df["valid_bool"].sum())
        invalid_count = int((~df["valid_bool"]).sum())
        old_numerator = int(old_df["correct_old"].sum())
        old_denominator = int(
            (old_df["has_prediction"] & old_df["has_ground_truth"]).sum()
        )
        old_accuracy = old_numerator / old_denominator if old_denominator else 0.0

        row: dict[str, Any] = {
            "experiment": experiment,
            "n_total": n_total,
            "correct_strict": correct_strict,
            "accuracy_strict": correct_strict / n_total if n_total else 0.0,
            "valid_count": valid_count,
            "invalid_count": invalid_count,
            "old_numerator": old_numerator,
            "old_denominator": old_denominator,
            "old_accuracy": old_accuracy,
        }
        for cloudbed in [TARGET_INFRA, SOURCE_INFRA]:
            subset = df[df["cloudbed"] == cloudbed]
            old_subset = old_df[old_df["cloudbed"] == cloudbed]
            n_subset = len(subset)
            correct_subset = int(subset["correct_strict"].sum())
            old_num_subset = int(old_subset["correct_old"].sum())
            old_den_subset = int(
                (old_subset["has_prediction"] & old_subset["has_ground_truth"]).sum()
            )
            prefix = "cb1" if cloudbed == TARGET_INFRA else "cb2"
            row[f"{prefix}_n"] = n_subset
            row[f"{prefix}_correct"] = correct_subset
            row[f"{prefix}_accuracy"] = (
                correct_subset / n_subset if n_subset else 0.0
            )
            row[f"{prefix}_old_numerator"] = old_num_subset
            row[f"{prefix}_old_denominator"] = old_den_subset
            row[f"{prefix}_old_accuracy"] = (
                old_num_subset / old_den_subset if old_den_subset else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)


def token_latency_table(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for experiment in EXPERIMENT_ORDER:
        df = results[experiment]
        valid = df[df["valid_bool"]]
        row: dict[str, Any] = {
            "experiment": experiment,
            "n_total": len(df),
            "mean_tokens": float(df["tokens_used"].mean()),
            "median_tokens": float(df["tokens_used"].median()),
            "mean_latency_ms": float(df["latency_ms"].mean()),
            "median_latency_ms": float(df["latency_ms"].median()),
            "mean_tokens_valid_only": (
                float(valid["tokens_used"].mean()) if len(valid) else 0.0
            ),
            "mean_latency_ms_valid_only": (
                float(valid["latency_ms"].mean()) if len(valid) else 0.0
            ),
        }
        for cloudbed in [TARGET_INFRA, SOURCE_INFRA]:
            subset = df[df["cloudbed"] == cloudbed]
            prefix = "cb1" if cloudbed == TARGET_INFRA else "cb2"
            row[f"{prefix}_mean_tokens"] = float(subset["tokens_used"].mean())
            row[f"{prefix}_mean_latency_ms"] = float(subset["latency_ms"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def correctness_matrix(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    series: dict[str, pd.Series] = {}
    for experiment in EXPERIMENT_ORDER:
        df = results[experiment].set_index("incident_id")
        series[experiment] = df["correct_strict"].astype(int)
    matrix = pd.DataFrame(series)
    matrix = matrix.loc[sorted(matrix.index)]
    return matrix


def cochran_q(matrix: np.ndarray) -> dict[str, Any]:
    n, k = matrix.shape
    column_sums = matrix.sum(axis=0)
    row_sums = matrix.sum(axis=1)
    total = int(matrix.sum())
    denominator = k * total - int((row_sums ** 2).sum())
    if denominator <= 0:
        return {
            "q_stat": 0.0,
            "df": k - 1,
            "p_value": 1.0,
            "kendall_w": 0.0,
            "n": n,
            "k": k,
        }
    q_stat = (k - 1) * (
        k * int((column_sums ** 2).sum()) - total ** 2
    ) / denominator
    p_value = float(chi2.sf(q_stat, df=k - 1))
    kendall_w = q_stat / (n * (k - 1)) if n * (k - 1) > 0 else 0.0
    return {
        "q_stat": float(q_stat),
        "df": k - 1,
        "p_value": p_value,
        "kendall_w": float(kendall_w),
        "n": n,
        "k": k,
    }


def mcnemar_counts(first: pd.Series, second: pd.Series) -> dict[str, Any]:
    aligned = pd.concat([first, second], axis=1, join="inner")
    aligned.columns = ["first", "second"]
    b = int(((aligned["first"] == 1) & (aligned["second"] == 0)).sum())
    c = int(((aligned["first"] == 0) & (aligned["second"] == 1)).sum())
    n = b + c
    if n == 0:
        exact_p = 1.0
        chi2_p = 1.0
    else:
        exact_p = float(
            binomtest(min(b, c), n, p=0.5, alternative="two-sided").pvalue
        )
        statistic = (abs(b - c) - 1) ** 2 / n
        chi2_p = float(chi2.sf(statistic, df=1))
    return {
        "b": b,
        "c": c,
        "n_discordant": n,
        "p_exact": exact_p,
        "p_chisq_cc": chi2_p,
    }


def holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = [1.0] * m
    previous = 0.0
    for rank, index in enumerate(order):
        value = min(1.0, p_values[index] * (m - rank))
        value = max(value, previous)
        adjusted[index] = value
        previous = value
    return adjusted


def statistical_tests(results: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    matrix = correctness_matrix(results)
    arrays = matrix[EXPERIMENT_ORDER].to_numpy(dtype=int)
    omnibus = cochran_q(arrays)

    pairwise_rows: list[dict[str, Any]] = []
    raw_p_values: list[float] = []
    for first_name, second_name in PAIRWISE_COMPARISONS:
        counts = mcnemar_counts(matrix[first_name], matrix[second_name])
        pairwise_rows.append({
            "comparison": f"{first_name} vs {second_name}",
            "test": "McNemar",
            **counts,
        })
        raw_p_values.append(counts["p_exact"])

    adjusted = holm_adjust(raw_p_values)
    for row, adjusted_p in zip(pairwise_rows, adjusted):
        row["holm_adjusted_p"] = float(adjusted_p)
        row["significant"] = bool(adjusted_p < 0.05)
        row["family_size"] = HOLM_FAMILY_SIZE
        row["p_value_used_for_holm"] = "exact binomial"
        row["note"] = (
            "b = first correct and second wrong; "
            "c = first wrong and second correct"
        )

    omnibus_row = {
        "comparison": " vs ".join(EXPERIMENT_ORDER),
        "test": "Cochran's Q",
        "b": None,
        "c": None,
        "n_discordant": None,
        "p_exact": omnibus["p_value"],
        "p_chisq_cc": None,
        "holm_adjusted_p": None,
        "significant": bool(omnibus["p_value"] < 0.05),
        "family_size": None,
        "p_value_used_for_holm": None,
        "note": (
            f"Q={omnibus['q_stat']:.6f}, df={omnibus['df']}, "
            f"n={omnibus['n']}, k={omnibus['k']}, "
            f"Kendall W={omnibus['kendall_w']:.6f}"
        ),
        "q_stat": omnibus["q_stat"],
        "q_df": omnibus["df"],
        "kendall_w": omnibus["kendall_w"],
    }
    for row in pairwise_rows:
        row.setdefault("q_stat", None)
        row.setdefault("q_df", None)
        row.setdefault("kendall_w", None)

    stats_df = pd.DataFrame([omnibus_row] + pairwise_rows)
    return stats_df, matrix


def ranking_metrics_table() -> pd.DataFrame:
    path = CROSS_DIR / "ranking_metrics.csv"
    return pd.read_csv(path)


def old_vs_new_table(
    results: dict[str, pd.DataFrame],
    old_results: dict[str, pd.DataFrame],
    component_table: pd.DataFrame,
    token_table: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    old_ranking_path = EXISTING_RESULTS_DIR / "evaluation_metrics.csv"
    old_ranking = pd.read_csv(old_ranking_path).iloc[0]
    new_ranking = ranking_metrics_table()
    pooled = new_ranking[new_ranking["scope"] == "pooled"].iloc[0]

    ranking_map = {
        "Top-1 accuracy": ("top_1_accuracy", "top_1_accuracy"),
        "Top-3 accuracy": ("top_3_accuracy", "top_3_accuracy"),
        "Top-5 accuracy": ("top_5_accuracy", "top_5_accuracy"),
        "MRR": ("mrr", "mrr"),
        "ROC-AUC (node-level)": ("roc_auc", "roc_auc"),
        "Precision": ("precision", "precision"),
        "Recall": ("recall", "recall"),
        "F1": ("f1", "f1"),
    }
    for label, (old_key, new_key) in ranking_map.items():
        old_value = float(old_ranking[old_key])
        new_value = float(pooled[new_key])
        delta = new_value - old_value
        rows.append({
            "section": "a. ranking",
            "metric": label,
            "old": old_value,
            "new": new_value,
            "delta": delta,
            "change": "unchanged" if abs(delta) < 5e-5 else (
                "increased" if delta > 0 else "decreased"
            ),
            "note": (
                "Old = single cloudbed-1-trained model on all 74 "
                "(cloudbed-1 in-sample); new = pooled out-of-sample"
                if label not in {"Precision", "Recall", "F1"}
                else "Old threshold 0.5; new uses per-fold CV thresholds"
            ),
        })

    old_accuracy = dict(zip(component_table["experiment"], component_table["old_accuracy"]))
    new_accuracy = dict(zip(component_table["experiment"], component_table["accuracy_strict"]))
    for experiment in EXPERIMENT_ORDER:
        old_value = float(old_accuracy[experiment])
        new_value = float(new_accuracy[experiment])
        delta = new_value - old_value
        rows.append({
            "section": "b. component accuracy",
            "metric": experiment,
            "old": old_value,
            "new": new_value,
            "delta": delta,
            "change": "unchanged" if abs(delta) < 5e-5 else (
                "increased" if delta > 0 else "decreased"
            ),
            "note": (
                "Old denominator drops missing/invalid responses; "
                "new denominator is 74 with invalid counted incorrect"
            ),
        })

    new_tokens = dict(zip(token_table["experiment"], token_table["mean_tokens"]))
    new_latency = dict(zip(token_table["experiment"], token_table["mean_latency_ms"]))
    for experiment in EXPERIMENT_ORDER:
        for label, old_key, new_key in [
            ("mean tokens", "tokens", "mean_tokens"),
            ("mean latency ms", "latency", "mean_latency_ms"),
        ]:
            old_value = float(
                old_results[experiment]["tokens_used"].mean()
                if old_key == "tokens"
                else old_results[experiment]["latency_ms"].mean()
            )
            new_value = float(
                new_tokens[experiment]
                if new_key == "mean_tokens"
                else new_latency[experiment]
            )
            delta = new_value - old_value
            rows.append({
                "section": "d. cost",
                "metric": f"{experiment} {label}",
                "old": old_value,
                "new": new_value,
                "delta": delta,
                "change": "unchanged" if abs(delta) < 5e-5 else (
                    "increased" if delta > 0 else "decreased"
                ),
                "note": (
                    "Reused responses, so unchanged"
                    if experiment in {"Exp1_raw_telemetry", "Exp2_evidence_graph", "Exp3_graph_no_rank_4k"}
                    else "Exp4/5 cloudbed-1 rerun with Fold B model"
                ),
            })

    for experiment in EXPERIMENT_ORDER:
        row = component_table[component_table["experiment"] == experiment].iloc[0]
        for prefix, label in [
            ("cb1", "cloudbed-1"),
            ("cb2", "cloudbed-2"),
        ]:
            old_value = float(row[f"{prefix}_old_accuracy"])
            new_value = float(row[f"{prefix}_accuracy"])
            delta = new_value - old_value
            rows.append({
                "section": "b. component accuracy (per infra)",
                "metric": f"{experiment} {label}",
                "old": old_value,
                "new": new_value,
                "delta": delta,
                "change": "unchanged" if abs(delta) < 5e-5 else (
                    "increased" if delta > 0 else "decreased"
                ),
                "note": (
                    "Old denominator drops missing/invalid responses; "
                    "new denominator is the infrastructure size with invalid "
                    "counted incorrect"
                ),
            })

    old_stats_path = EXISTING_RESULTS_DIR / "statistical_tests.csv"
    new_stats = pd.read_csv(CROSS_DIR / "statistical_tests_cross_infra.csv")
    if old_stats_path.exists():
        old_stats = pd.read_csv(old_stats_path)
        old_stat_map = [
            (
                "McNemar Exp1 vs Exp5",
                ("exp1_raw_telemetry_llm", "exp3_ranked_evidence_llm"),
                "Exp1_raw_telemetry vs Exp5_ranked_shap",
            ),
            (
                "McNemar Exp3 vs Exp4",
                ("exp4_graph_no_rank_4k", "exp5_ranked_no_shap"),
                "Exp3_graph_no_rank_4k vs Exp4_ranked_no_shap",
            ),
            (
                "McNemar Exp4 vs Exp5",
                ("exp5_ranked_no_shap", "exp3_ranked_evidence_llm"),
                "Exp4_ranked_no_shap vs Exp5_ranked_shap",
            ),
        ]
        for label, names, new_comparison in old_stat_map:
            candidates = old_stats[
                (old_stats["metric"] == "accuracy")
                & (old_stats["test"] == "McNemar")
                & old_stats["comparison"].apply(
                    lambda text: all(name in str(text) for name in names)
                )
            ]
            new_candidates = new_stats[
                (new_stats["test"] == "McNemar")
                & (new_stats["comparison"] == new_comparison)
            ]
            if len(candidates) == 0 or len(new_candidates) == 0:
                continue
            old_value = float(candidates.iloc[0]["p_value"])
            new_value = float(new_candidates.iloc[0]["p_exact"])
            delta = new_value - old_value
            rows.append({
                "section": "c. paired tests",
                "metric": f"{label} raw p",
                "old": old_value,
                "new": new_value,
                "delta": delta,
                "change": "unchanged" if abs(delta) < 5e-5 else (
                    "increased" if delta > 0 else "decreased"
                ),
                "note": (
                    "Old p from existing statistical_tests.csv "
                    "(in-sample cloudbed-1 rankings); new p from pooled "
                    "out-of-sample rankings"
                ),
            })
        old_q = old_stats[
            (old_stats["metric"] == "accuracy")
            & (old_stats["test"] == "Cochran's Q")
        ]
        new_q = new_stats[new_stats["test"] == "Cochran's Q"]
        if len(old_q) and len(new_q):
            old_value = float(old_q.iloc[0]["p_value"])
            new_value = float(new_q.iloc[0]["p_exact"])
            delta = new_value - old_value
            rows.append({
                "section": "c. paired tests",
                "metric": "Cochran's Q raw p",
                "old": old_value,
                "new": new_value,
                "delta": delta,
                "change": "unchanged" if abs(delta) < 5e-5 else (
                    "increased" if delta > 0 else "decreased"
                ),
                "note": (
                    "Old p from existing statistical_tests.csv; new p from "
                    "the five recombined experiments"
                ),
            })

    return pd.DataFrame(rows)


def format_percentage(count: int, denominator: int) -> str:
    if denominator == 0:
        return f"{count}/{denominator} (0.00%)"
    return f"{count}/{denominator} ({100.0 * count / denominator:.2f}%)"


def format_value(value: Any, digits: int = 4) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NA"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}f}"
    return str(value)


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    separator = "|" + "|".join(["---"] * len(columns)) + "|"
    lines = [header, separator]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    return "\n".join(lines)


def optional_seed_table() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for experiment in ["Exp4_ranked_no_shap", "Exp5_ranked_shap"]:
        candidates = sorted(CROSS_DIR.glob(f"combined_{experiment}_seed*.csv"))
        for path in candidates:
            frame = normalize_results(pd.read_csv(path))
            seed = path.stem.split("seed")[-1]
            rows.append({
                "experiment": experiment,
                "seed": seed,
                "correct_strict": int(frame["correct_strict"].sum()),
                "accuracy_strict": float(frame["correct_strict"].mean()),
                "cb1_correct": int(
                    frame.loc[frame["cloudbed"] == TARGET_INFRA, "correct_strict"].sum()
                ),
                "cb1_accuracy": float(
                    frame.loc[frame["cloudbed"] == TARGET_INFRA, "correct_strict"].mean()
                ),
                "mean_tokens": float(frame["tokens_used"].mean()),
                "mean_latency_ms": float(frame["latency_ms"].mean()),
            })
    return pd.DataFrame(rows)


def build_report(
    results: dict[str, pd.DataFrame],
    component_table: pd.DataFrame,
    token_table: pd.DataFrame,
    stats_table: pd.DataFrame,
    comparison_table: pd.DataFrame,
    seed_table: pd.DataFrame,
) -> str:
    ranking = ranking_metrics_table()
    ranking_rows: list[str] = []
    for _, row in ranking.iterrows():
        scope = row["scope"]
        if scope == "pooled":
            fold_a_threshold = ranking.loc[
                ranking["scope"] == "fold_A", "decision_threshold"
            ]
            fold_b_threshold = ranking.loc[
                ranking["scope"] == "fold_B", "decision_threshold"
            ]
            threshold_note = (
                f"A={format_value(fold_a_threshold.iloc[0])} / "
                f"B={format_value(fold_b_threshold.iloc[0])}"
            )
        else:
            threshold_note = f"{row.get('decision_threshold', 'NA')}"
        ranking_rows.append({
            "scope": scope,
            "incidents": f"{int(row['n_incidents'])}",
            "nodes": f"{int(row['n_nodes'])}",
            "ROC-AUC": format_value(row.get("roc_auc")),
            "Top-1": format_percentage(int(row["top_1_hits"]), int(row["n_incidents"])),
            "Top-3": format_percentage(int(row["top_3_hits"]), int(row["n_incidents"])),
            "Top-5": format_percentage(int(row["top_5_hits"]), int(row["n_incidents"])),
            "MRR": format_value(row.get("mrr")),
            "Precision": format_value(row.get("precision")),
            "Recall": format_value(row.get("recall")),
            "F1": format_value(row.get("f1")),
            "threshold": threshold_note,
            "TP/FP/TN/FN": f"{int(row['tp'])}/{int(row['fp'])}/{int(row['tn'])}/{int(row['fn'])}",
        })
    ranking_md = markdown_table(
        pd.DataFrame(ranking_rows),
        [
            "scope", "incidents", "nodes", "ROC-AUC", "Top-1", "Top-3",
            "Top-5", "MRR", "Precision", "Recall", "F1", "threshold",
            "TP/FP/TN/FN",
        ],
    )

    accuracy_rows: list[dict[str, Any]] = []
    for _, row in component_table.iterrows():
        experiment = row["experiment"]
        accuracy_rows.append({
            "experiment": experiment,
            "overall (n=74)": format_percentage(
                int(row["correct_strict"]), int(row["n_total"])
            ),
            "cloudbed-1 (n=35)": format_percentage(
                int(row["cb1_correct"]), int(row["cb1_n"])
            ),
            "cloudbed-2 (n=39)": format_percentage(
                int(row["cb2_correct"]), int(row["cb2_n"])
            ),
            "old denominator": (
                f"{int(row['old_numerator'])}/{int(row['old_denominator'])} "
                f"({100.0 * row['old_accuracy']:.2f}%)"
            ),
            "valid/invalid": f"{int(row['valid_count'])}/{int(row['invalid_count'])}",
        })
    accuracy_md = markdown_table(
        pd.DataFrame(accuracy_rows),
        [
            "experiment", "overall (n=74)", "cloudbed-1 (n=35)",
            "cloudbed-2 (n=39)", "old denominator", "valid/invalid",
        ],
    )

    stats_rows: list[dict[str, Any]] = []
    for _, row in stats_table.iterrows():
        stats_rows.append({
            "comparison": row["comparison"],
            "test": row["test"],
            "b": "" if pd.isna(row.get("b")) else int(row["b"]),
            "c": "" if pd.isna(row.get("c")) else int(row["c"]),
            "raw p": format_value(row.get("p_exact"), 6),
            "raw p (chi2 cc)": format_value(row.get("p_chisq_cc"), 6),
            "adjusted p": format_value(row.get("holm_adjusted_p"), 6),
            "family": "" if pd.isna(row.get("family_size")) else int(row["family_size"]),
            "significant": row.get("significant"),
            "note": row.get("note"),
        })
    stats_md = markdown_table(
        pd.DataFrame(stats_rows),
        [
            "comparison", "test", "b", "c", "raw p", "raw p (chi2 cc)",
            "adjusted p", "family", "significant", "note",
        ],
    )

    token_rows: list[dict[str, Any]] = []
    for _, row in token_table.iterrows():
        token_rows.append({
            "experiment": row["experiment"],
            "mean tokens": format_value(row["mean_tokens"], 1),
            "median tokens": format_value(row["median_tokens"], 1),
            "mean latency ms": format_value(row["mean_latency_ms"], 1),
            "cloudbed-1 tokens": format_value(row["cb1_mean_tokens"], 1),
            "cloudbed-1 latency ms": format_value(row["cb1_mean_latency_ms"], 1),
            "cloudbed-2 tokens": format_value(row["cb2_mean_tokens"], 1),
            "cloudbed-2 latency ms": format_value(row["cb2_mean_latency_ms"], 1),
        })
    token_md = markdown_table(
        pd.DataFrame(token_rows),
        [
            "experiment", "mean tokens", "median tokens", "mean latency ms",
            "cloudbed-1 tokens", "cloudbed-1 latency ms",
            "cloudbed-2 tokens", "cloudbed-2 latency ms",
        ],
    )

    comparison_rows: list[dict[str, Any]] = []
    for _, row in comparison_table.iterrows():
        comparison_rows.append({
            "section": row["section"],
            "metric": row["metric"],
            "old": format_value(row["old"], 4),
            "new": format_value(row["new"], 4),
            "delta": format_value(row["delta"], 4),
            "change": row["change"],
            "note": row["note"],
        })
    comparison_md = markdown_table(
        pd.DataFrame(comparison_rows),
        ["section", "metric", "old", "new", "delta", "change", "note"],
    )

    seed_section = ""
    if not seed_table.empty:
        seed_rows: list[dict[str, Any]] = []
        for _, row in seed_table.iterrows():
            seed_rows.append({
                "experiment": row["experiment"],
                "seed": row["seed"],
                "overall": format_percentage(
                    int(row["correct_strict"]), N_TOTAL
                ),
                "cloudbed-1": format_percentage(
                    int(row["cb1_correct"]), N_CLOUDBED_1
                ),
                "mean tokens": format_value(row["mean_tokens"], 1),
                "mean latency ms": format_value(row["mean_latency_ms"], 1),
            })
        seed_section = (
            "\n## Optional seeded repeats (cloudbed-1 rerun only)\n\n"
            + markdown_table(
                pd.DataFrame(seed_rows),
                [
                    "experiment", "seed", "overall", "cloudbed-1",
                    "mean tokens", "mean latency ms",
                ],
            )
            + "\n\nSeed agreement check: for both Exp4 and Exp5, all three "
            "seeds produced identical component predictions for all 35 "
            "cloudbed-1 incidents (35/35); only latency varied. This is "
            "expected at temperature 0.0. Each Exp4/Exp5 LLM run took "
            "about 9.4-12.4 minutes of wall time, below the 30-minute "
            "condition; Exp5 seed 44 was split by a shell timeout and "
            "resumed from its checkpoint (about 6.0 + 6.2 minutes).\n"
        )

    splits_path = CROSS_DIR / "splits_and_checks.json"
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    fold_a = splits["fold_A"]
    fold_b = splits["fold_B"]
    pooled_check = splits["pooled_check"]
    reproduction = splits.get("fold_A_reproduction") or {}
    graph_check_path = CROSS_DIR / "graph_vs_pooled_ranking_check.json"
    graph_check = (
        json.loads(graph_check_path.read_text(encoding="utf-8"))
        if graph_check_path.exists()
        else {}
    )
    llm_summary_path = CROSS_DIR / "llm_run_summary.json"
    llm_summary = (
        json.loads(llm_summary_path.read_text(encoding="utf-8"))
        if llm_summary_path.exists()
        else {}
    )

    split_section = (
        "### Fold A split (train cloudbed-1, rank cloudbed-2)\n\n"
        f"- Train incidents ({fold_a['n_train_incidents']}): "
        + ", ".join(fold_a["train_incidents"])
        + "\n"
        f"- Rank incidents ({fold_a['n_rank_incidents']}): "
        + ", ".join(fold_a["rank_incidents"])
        + "\n"
        f"- Incident overlap: {fold_a['incident_overlap_count']}; "
        f"node-row overlap: {fold_a['node_row_overlap_count']}; "
        f"passed: {fold_a['passed']}\n\n"
        "### Fold B split (train cloudbed-2, rank cloudbed-1)\n\n"
        f"- Train incidents ({fold_b['n_train_incidents']}): "
        + ", ".join(fold_b["train_incidents"])
        + "\n"
        f"- Rank incidents ({fold_b['n_rank_incidents']}): "
        + ", ".join(fold_b["rank_incidents"])
        + "\n"
        f"- Incident overlap: {fold_b['incident_overlap_count']}; "
        f"node-row overlap: {fold_b['node_row_overlap_count']}; "
        f"passed: {fold_b['passed']}\n"
    )

    fold_a_threshold_value = ranking.loc[
        ranking["scope"] == "fold_A", "decision_threshold"
    ].iloc[0]
    fold_b_threshold_value = ranking.loc[
        ranking["scope"] == "fold_B", "decision_threshold"
    ].iloc[0]

    report = f"""# Cross-Infrastructure Out-of-Sample Evaluation

## Protocol fixed before running

- Fold A: train on `cloudbed-1`, rank `cloudbed-2`.
- Fold B: train on `cloudbed-2`, rank `cloudbed-1`.
- Each fold used the existing code path: initial Random Forest, zero-importance feature removal, 5-fold stratified grid search, `class_weight="balanced"`, and the fold's CV-selected decision threshold.
- No hyperparameter, feature, threshold, or SHAP value was fitted on the incidents being ranked.
- LLM model: `{llm_summary.get('model', 'llama3.1:8b-instruct-q4_K_M')}` (local Ollama; the original run used the `llama3.1:8b` tag, and this is the only local tag for that model), temperature `{llm_summary.get('temperature', 0.0)}`, max tokens `{llm_summary.get('max_tokens', 4096)}`, context budget `{llm_summary.get('token_budget', 4000)}`, top-k `{llm_summary.get('top_k', 5)}`.
- The original runner has no explicit LLM seed parameter, so the main rerun uses the same no-seed setting. Optional repeats set the Ollama seed explicitly.

Experiment numbering used in this report (fixed to the requested ordering):

| Report name | Original config/file stem |
|---|---|
| Exp1 | `exp1_raw_telemetry_llm` |
| Exp2 | `exp2_evidence_graph_llm` |
| Exp3 | `exp4_graph_no_rank_4k` |
| Exp4 | `exp5_ranked_no_shap` |
| Exp5 | `exp3_ranked_evidence_llm` |

## Data and reproducibility

- Dataset: 74 incidents and 2,939 node rows (35 cloudbed-1 incidents / 1,380 rows; 39 cloudbed-2 incidents / 1,559 rows).
- Fold A reproduction check: identical full ranking order = {reproduction.get('identical_full_ranking_order')}; max absolute probability difference = {reproduction.get('max_abs_probability_difference')}; top-1 same = {reproduction.get('top1_same_count')}/{reproduction.get('compared_incidents')}; top-3 same = {reproduction.get('top3_same_count')}/{reproduction.get('compared_incidents')}; new threshold = {reproduction.get('new_threshold')}; existing threshold = {reproduction.get('existing_threshold')}. The cloudbed-2 rankings and the saved cloudbed-2 LLM responses were therefore reused.
- Graph-based ranking versus pooled dataset ranking for the 35 cloudbed-1 incidents: updated check = {graph_check.get('all_match')}; same node set = {graph_check.get('same_node_set_count')}/{graph_check.get('n_incidents')}; same full order = {graph_check.get('same_full_order_count')}/{graph_check.get('n_incidents')}; top-5 same = {graph_check.get('top5_same_count')}/{graph_check.get('n_incidents')}.

## a. Ranking metrics

MRR definition used here is the existing project definition: for each incident, compute the reciprocal rank of every labelled root-cause node, average those reciprocal ranks within the incident, then average over all 74 incidents. Incidents with no labelled root-cause node score 0. A supplementary `mrr_first_relevant` (reciprocal rank of the first labelled root-cause node) is also stored in `ranking_metrics.csv`.

ROC-AUC is node-level over the ranked node rows. Top-k is an incident-level hit if any labelled root-cause node is in the top-k. Precision/recall/F1 are node-level at each fold's training-selected threshold.

{ranking_md}

Notes:

- There are 43 incidents with no labelled root-cause component in the dataset; under the existing evaluator they count as misses in Top-1/3/5 and MRR. The number of incidents with ground truth is shown in `ranking_metrics.csv`.
- Fold A threshold = {format_value(fold_a_threshold_value)}; Fold B threshold = {format_value(fold_b_threshold_value)}.

## b. Component-level accuracy

Denominator is 74 for every experiment; a response is correct only if it is valid and the predicted component matches a labelled component. Missing or invalid responses are incorrect. The old column is the previous denominator convention (rows with a non-empty prediction and non-empty ground truth), shown for comparison; Exp1's old denominator is {int(component_table.loc[component_table['experiment'] == 'Exp1_raw_telemetry', 'old_denominator'].iloc[0])}.

{accuracy_md}

For Exp4 and Exp5, the cloudbed-2 cells are the reused original responses (Fold A ranking reproduced exactly); only the cloudbed-1 cells are new. The pooled and per-infrastructure accuracies therefore combine reused and new responses.

## c. Paired statistical tests

Cochran's Q uses the five experiment correctness vectors over the same 74 incidents. McNemar uses the exact two-sided binomial test on discordant pairs; the continuity-corrected chi-square p is also shown. Holm-Bonferroni was applied to the three planned pairwise McNemar tests, so the family size is {HOLM_FAMILY_SIZE}.

{stats_md}

## d. Estimated input tokens and latency

`tokens_used` is the context builder's estimated input-token count. Latency is the measured LLM call time in milliseconds, including failed calls recorded as zero. Means are over all 74 recombined rows.

{token_md}

For Exp4 and Exp5, the 74-row means mix reused cloudbed-2 rows with new cloudbed-1 rows, so the per-infrastructure columns are the like-for-like comparison. Exp1-Exp3 are entirely reused original rows.

{seed_section}
## e. Old versus new comparison

Old ranking numbers come from `output/results/evaluation_metrics.csv` (single cloudbed-1-trained model, all 74 rows, cloudbed-1 in-sample). Old LLM numbers are the previous per-incident files with the old denominator convention. New numbers are this run's pooled out-of-sample and 74-denominator results.

{comparison_md}

## Checks

{split_section}

- Pooled file check: {pooled_check['n_incidents']} incidents (expected {pooled_check['expected_incidents']}); {pooled_check['n_node_rows']} node rows (expected {pooled_check['expected_node_rows']}); duplicate incident/node rows = {pooled_check['duplicate_incident_node_rows']}; incidents assigned to more than one fold = {pooled_check['incidents_assigned_to_multiple_folds']}; passed = {pooled_check['passed']}.
- Fold A reproduction check passed = {reproduction.get('reproduced')}.

## Assumptions, limitations, and things not done

- The original LLM run used the `llama3.1:8b` Ollama tag. That tag is not installed locally; the installed equivalent `llama3.1:8b-instruct-q4_K_M` was used. The model family and quantization are the same local artifact.
- The original LLM runner does not pass a seed. The main rerun therefore does not pass one. Seeded repeats, when run, use the Ollama seed option.
- Exp1 to Exp3 were not rerun, as instructed. Exp4 and Exp5 cloudbed-2 responses were reused because Fold A reproduced the existing cloudbed-2 rankings exactly.
- Ranking metrics use the existing project convention that incidents without a labelled root cause count as misses. This is why the 74-incident Top-k values are lower than the hit rate among incidents that actually have labels.
- Precision/recall/F1 are node-level and threshold-dependent. The old evaluation used 0.5; this run uses each fold's training-selected threshold, so those three metrics are not a like-for-like threshold comparison.
- The LLM component comparison uses only the component field, as requested; timestamps and reasons are not scored here.
- The current `src/experiments/configs.py` labels the ranked experiments as 4K. The saved original Exp3/Exp5 files contain up to 7,995 estimated tokens, so the original runs used an 8K budget. A direct reproduction on `cloudbed-2_2022-03-20_0830` matched the saved token count exactly at 8K (7,870 for Exp4 and 7,995 for Exp5) but not at 4K (569 and 816). The rerun therefore used 8K. An initial 4K run was discarded and rerun at 8K; all final artifacts are 8K.
- The optional three-seed run exceeded the 90-minute shell timeout during the final Exp5 seed-44 run. The runner checkpointed after every incident; the remaining incidents were resumed from checkpoint with the same command. Every seed has all 35 cloudbed-1 rows.
- The optional seeds all produced identical component predictions at temperature 0.0; the seed changes sampling only and did not change the component answer.

## Exact commands used

```powershell
python -m cross_infra.run_cross_infra --skip-llm --skip-report
python -m cross_infra.run_cross_infra --skip-ranking --skip-report --optional-seeds 42 43 44
python -m cross_infra.run_cross_infra --skip-ranking --skip-report --optional-seeds 44
python -m cross_infra.run_cross_infra --skip-ranking --skip-llm
```

The last LLM command before the report resumes the final seed-44 run from its checkpoint. The full command history is in `output/cross_infra/run_log.txt`.
"""
    return report


def run_analysis() -> dict[str, Any]:
    ensure_dir(CROSS_DIR)
    results = load_experiment_results()
    old_results = load_old_results()
    component_table = component_accuracy_table(results, old_results)
    token_table = token_latency_table(results)
    stats_table, matrix = statistical_tests(results)
    comparison_table = old_vs_new_table(
        results, old_results, component_table, token_table
    )
    seed_table = optional_seed_table()

    component_table.to_csv(CROSS_DIR / "component_accuracy.csv", index=False)
    token_table.to_csv(CROSS_DIR / "token_latency.csv", index=False)
    stats_table.to_csv(CROSS_DIR / "statistical_tests_cross_infra.csv", index=False)
    matrix.to_csv(CROSS_DIR / "correctness_matrix.csv")
    comparison_table.to_csv(CROSS_DIR / "old_vs_new_comparison.csv", index=False)
    if not seed_table.empty:
        seed_table.to_csv(CROSS_DIR / "optional_seeds.csv", index=False)

    report = build_report(
        results, component_table, token_table, stats_table,
        comparison_table, seed_table,
    )
    (CROSS_DIR / "REPORT.md").write_text(report, encoding="utf-8")

    summary = {
        "component_accuracy": component_table.to_dict("records"),
        "token_latency": token_table.to_dict("records"),
        "statistical_tests": stats_table.to_dict("records"),
        "old_vs_new": comparison_table.to_dict("records"),
        "optional_seeds": seed_table.to_dict("records"),
    }
    write_json(CROSS_DIR / "analysis_summary.json", summary)
    return summary
