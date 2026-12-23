from __future__ import annotations

import ast
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2, friedmanchisquare, wilcoxon

from src.utils.matching import any_component_match
def _get_binary_accuracy(df: pd.DataFrame) -> pd.Series:
    result = []
    for _, row in df.iterrows():
        predicted = str(row.get("predicted_component", "")).strip().lower()
        gt_raw = row.get("ground_truth_components", [])
        if isinstance(gt_raw, str):
            try:
                gt_raw = ast.literal_eval(gt_raw)
            except Exception:
                gt_raw = [gt_raw]
        if not isinstance(gt_raw, list):
            gt_raw = [gt_raw]
        if not predicted or not gt_raw:
            result.append(0)
        elif any_component_match(predicted, gt_raw):
            result.append(1)
        else:
            result.append(0)
    return pd.Series(result, index=df.index)


def _align_dfs(
    df1: pd.DataFrame, df2: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    common = df1.index.intersection(df2.index)
    return df1.loc[common], df2.loc[common]


def mcnemar_test(
    df1: pd.DataFrame, df2: pd.DataFrame,
) -> tuple[float, float]:
    df1_a, df2_a = _align_dfs(df1, df2)
    acc1 = _get_binary_accuracy(df1_a)
    acc2 = _get_binary_accuracy(df2_a)

    b = int(((acc1 == 1) & (acc2 == 0)).sum())
    c = int(((acc1 == 0) & (acc2 == 1)).sum())

    if b + c == 0:
        return 1.0, 0.0

    stat = (abs(b - c) - 1) ** 2 / (b + c)
    p_value = 1.0 - chi2.cdf(stat, df=1)

    n = b + c
    g = (b - c) / n if n > 0 else 0.0
    cohens_g = abs(g)

    return round(p_value, 6), round(cohens_g, 6)


def wilcoxon_test(
    df1: pd.DataFrame, df2: pd.DataFrame,
    col: str = "rcc",
) -> tuple[float, float]:
    df1_a, df2_a = _align_dfs(df1, df2)

    if col not in df1_a.columns or col not in df2_a.columns:
        return 1.0, 0.0

    vals1 = pd.to_numeric(df1_a[col], errors="coerce").fillna(0.0).astype(float)
    vals2 = pd.to_numeric(df2_a[col], errors="coerce").fillna(0.0).astype(float)

    diff = vals1 - vals2
    if (diff.abs() < 1e-10).all():
        return 1.0, 0.0

    try:
        stat, p_value = wilcoxon(vals1, vals2, alternative="two-sided")
    except ValueError:
        return 1.0, 0.0

    n = len(diff)
    if n == 0:
        return 1.0, 0.0

    rank_biserial = 1.0 - (4.0 * stat) / (n * (n + 1))

    return round(p_value, 6), round(rank_biserial, 6)


def cochran_q_test(
    *dfs: pd.DataFrame,
) -> tuple[float, float]:
    if len(dfs) < 3:
        return 1.0, 0.0

    aligned = [df.copy() for df in dfs]
    base_idx = aligned[0].index
    for i in range(1, len(aligned)):
        aligned[i] = aligned[i].loc[base_idx]

    k = len(aligned)
    n = len(base_idx)

    binary_matrix = np.zeros((n, k), dtype=int)
    for j, df in enumerate(aligned):
        binary_matrix[:, j] = _get_binary_accuracy(df).values

    col_sums = binary_matrix.sum(axis=0)
    row_sums = binary_matrix.sum(axis=1)

    total_sum = col_sums.sum()

    denominator = k * total_sum - (row_sums ** 2).sum()
    if denominator <= 0:
        return 1.0, 0.0

    q_stat = (k - 1) * (
        k * (col_sums ** 2).sum() - total_sum ** 2
    ) / denominator

    p_value = 1.0 - chi2.cdf(q_stat, df=k - 1)

    w = q_stat / (n * (k - 1)) if n * (k - 1) > 0 else 0.0

    return round(p_value, 6), round(w, 6)


def friedman_test(
    *dfs: pd.DataFrame, col: str = "rcc",
) -> tuple[float, float]:
    if len(dfs) < 3:
        return 1.0, 0.0

    aligned = [df.copy() for df in dfs]
    base_idx = aligned[0].index
    for i in range(1, len(aligned)):
        aligned[i] = aligned[i].loc[base_idx]

    groups: list[np.ndarray] = []
    for df in aligned:
        if col not in df.columns:
            return 1.0, 0.0
        vals = pd.to_numeric(df[col], errors="coerce").fillna(0.0).values
        groups.append(vals)

    try:
        stat, p_value = friedmanchisquare(*groups)
    except ValueError:
        return 1.0, 0.0

    if np.isnan(p_value) or np.isnan(stat):
        return 1.0, 0.0

    k = len(dfs)
    n = len(base_idx)
    kendall_w = stat / (n * (k - 1)) if n * (k - 1) > 0 else 0.0

    return round(p_value, 6), round(kendall_w, 6)


def apply_holm_bonferroni(
    results_df: pd.DataFrame,
    alpha: float = 0.05,
) -> pd.DataFrame:
    df = results_df.copy()

    if "p_value" not in df.columns:
        df["corrected_p"] = 1.0
        df["significant"] = False
        return df

    sorted_idx = df["p_value"].argsort()
    m = len(df)
    corrected = np.ones(m, dtype=float)
    significant = np.zeros(m, dtype=bool)

    for rank, idx in enumerate(sorted_idx):
        corrected[idx] = min(1.0, df.iloc[idx]["p_value"] * (m - rank))
        if rank > 0:
            corrected[idx] = max(corrected[idx], corrected[sorted_idx[rank - 1]])

    for i in range(m):
        significant[i] = corrected[i] < alpha

    df["corrected_p"] = [round(v, 6) for v in corrected]
    df["significant"] = list(significant)
    return df


def _effect_magnitude(
    test: str, effect_size: float,
) -> str:
    if test in ("McNemar", "Cochran's Q"):
        if effect_size < 0.1:
            return "small"
        elif effect_size < 0.3:
            return "medium"
        else:
            return "large"
    elif test == "Wilcoxon":
        if effect_size < 0.147:
            return "negligible"
        elif effect_size < 0.33:
            return "small"
        elif effect_size < 0.474:
            return "medium"
        else:
            return "large"
    elif test == "Friedman":
        if effect_size < 0.1:
            return "small"
        elif effect_size < 0.3:
            return "medium"
        else:
            return "large"
    return "unknown"


def run_statistical_tests(
    all_results: dict[str, pd.DataFrame],
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    if metrics is None:
        metrics = ["accuracy", "latency_ms", "tokens_used", "valid"]

    exp_names = list(all_results.keys())
    if len(exp_names) < 2:
        return pd.DataFrame()

    rows: list[dict[str, Any]] = []

    for metric in metrics:
        col = _metric_to_column(metric)
        for e1, e2 in combinations(exp_names, 2):
            df1 = all_results[e1]
            df2 = all_results[e2]
            comparison = f"{e1} vs {e2}"

            # McNemar (binary accuracy)
            if metric == "accuracy":
                p_val, effect = mcnemar_test(df1, df2)
                rows.append({
                    "comparison": comparison,
                    "metric": metric,
                    "test": "McNemar",
                    "p_value": p_val,
                    "effect_size": effect,
                    "effect_magnitude": _effect_magnitude("McNemar", effect),
                })

            # Wilcoxon (continuous metrics)
            if metric != "accuracy":
                p_val, effect = wilcoxon_test(df1, df2, col=col)
                rows.append({
                    "comparison": comparison,
                    "metric": metric,
                    "test": "Wilcoxon",
                    "p_value": p_val,
                    "effect_size": effect,
                    "effect_magnitude": _effect_magnitude("Wilcoxon", effect),
                })

        # Omnibus tests across all experiments
        if len(exp_names) >= 3:
            dfs = [all_results[e] for e in exp_names]

            if metric == "accuracy":
                p_val, effect = cochran_q_test(*dfs)
                rows.append({
                    "comparison": " vs ".join(exp_names),
                    "metric": metric,
                    "test": "Cochran's Q",
                    "p_value": p_val,
                    "effect_size": effect,
                    "effect_magnitude": _effect_magnitude("Cochran's Q", effect),
                })

            if metric != "accuracy":
                p_val, effect = friedman_test(*dfs, col=col)
                rows.append({
                    "comparison": " vs ".join(exp_names),
                    "metric": metric,
                    "test": "Friedman",
                    "p_value": p_val,
                    "effect_size": effect,
                    "effect_magnitude": _effect_magnitude("Friedman", effect),
                })

    result_df = pd.DataFrame(rows)
    if result_df.empty:
        return result_df

    result_df = apply_holm_bonferroni(result_df)
    return result_df


def _metric_to_column(metric: str) -> str:
    mapping = {
        "latency_ms": "latency_ms",
        "tokens_used": "tokens_used",
        "valid": "valid",
    }
    return mapping.get(metric, metric)
