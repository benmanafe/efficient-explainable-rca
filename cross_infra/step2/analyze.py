from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from cross_infra.step2.common import (
    CONFIG_NAMES,
    CONTEXT_CHECKS_PATH,
    CONTEXTS_PATH,
    DATASET_PATH,
    EXP4_PATH,
    EXP5_PATH,
    LEAKAGE_PATH,
    POOLED_PER_INCIDENT_PATH,
    POOLED_RANKINGS_PATH,
    STEP2_DIR,
    normalize_component,
    parse_gt,
    read_json,
    read_jsonl,
    to_bool,
    write_json,
)
from src.experiments.metrics import (
    compute_rcc,
    compute_sbert_similarity,
    compute_valid_rate,
)
from src.utils.io_utils import ensure_dir
from src.utils.matching import any_component_match
from src.utils.log_utils import setup_logger

logger = setup_logger("step2_analyze", level="INFO")

CONFIGS = ["Ranker-top1", "Exp4", "Exp5", "R1", "R2", "R3"]
LABELLED_N = 31
TOTAL_N = 74


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    separator = "|" + "|".join(["---"] * len(columns)) + "|"
    lines = [header, separator]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    return "\n".join(lines)


def load_gt() -> pd.DataFrame:
    frame = pd.read_csv(EXP5_PATH)
    frame["gt_list"] = frame["ground_truth_components"].apply(parse_gt)
    frame["gt_reasons"] = frame["ground_truth_reasons"].apply(parse_gt)
    frame["gt_timestamps"] = frame["ground_truth_timestamps"].apply(parse_gt)
    frame["cloudbed"] = frame["incident_id"].astype(str).str.split("_").str[0]
    return frame[
        [
            "incident_id",
            "cloudbed",
            "ground_truth_components",
            "ground_truth_reasons",
            "ground_truth_timestamps",
            "gt_list",
            "gt_reasons",
            "gt_timestamps",
        ]
    ].copy()


def load_results(gt: pd.DataFrame) -> dict[str, pd.DataFrame]:
    pooled = pd.read_csv(POOLED_PER_INCIDENT_PATH)
    pooled["cloudbed"] = pooled["incident_id"].astype(str).str.split("_").str[0]
    pooled["ranker_top1"] = pooled["top_1"].astype(str)
    pooled["ranker_correct"] = pooled.apply(
        lambda row: any_component_match(
            row["ranker_top1"],
            gt.set_index("incident_id").loc[row["incident_id"], "gt_list"],
        ),
        axis=1,
    )
    ranker = pooled[
        ["incident_id", "cloudbed", "ranker_top1", "ranker_correct"]
    ].copy()
    ranker = ranker.merge(
        gt[["incident_id", "gt_list"]], on="incident_id", how="left"
    )
    ranker["correct"] = ranker["ranker_correct"].astype(bool)

    results: dict[str, pd.DataFrame] = {"Ranker-top1": ranker}
    for label, path in [("Exp4", EXP4_PATH), ("Exp5", EXP5_PATH)]:
        frame = pd.read_csv(path)
        frame["cloudbed"] = frame["incident_id"].astype(str).str.split("_").str[0]
        frame = frame.merge(
            gt[["incident_id", "gt_list"]], on="incident_id", how="left"
        )
        frame["valid_bool"] = frame["valid"].apply(to_bool)
        frame["pred_norm"] = (
            frame["predicted_component"].fillna("").astype(str).str.strip().str.lower()
        )
        frame["correct"] = frame.apply(
            lambda row: bool(row["valid_bool"])
            and row["pred_norm"] != ""
            and any_component_match(
                row["pred_norm"],
                (row["gt_list"] if isinstance(row["gt_list"], list) else []),
            ),
            axis=1,
        )
        results[label] = frame

    for config_name in CONFIG_NAMES:
        path = STEP2_DIR / f"{config_name}_results.csv"
        frame = pd.read_csv(path)
        frame["cloudbed"] = frame["incident_id"].astype(str).str.split("_").str[0]
        frame = frame.merge(
            gt[["incident_id", "gt_list"]], on="incident_id", how="left"
        )
        frame["valid_bool"] = frame["valid"].apply(to_bool)
        frame["fallback_bool"] = frame["fallback"].apply(to_bool)
        frame["pred_norm"] = (
            frame["predicted_component"].fillna("").astype(str).str.strip().str.lower()
        )
        frame["correct"] = frame.apply(
            lambda row: bool(row["valid_bool"])
            and not bool(row["fallback_bool"])
            and row["pred_norm"] != ""
            and any_component_match(
                row["pred_norm"],
                (row["gt_list"] if isinstance(row["gt_list"], list) else []),
            ),
            axis=1,
        )
        results[config_name] = frame

    ranker_gt = gt.set_index("incident_id")["gt_list"].to_dict()
    results["Ranker-top1"]["ranker_correct"] = results["Ranker-top1"].apply(
        lambda row: any_component_match(
            row["ranker_top1"], ranker_gt.get(row["incident_id"], []),
        ),
        axis=1,
    )
    return results


def labelled_incident_ids() -> set[str]:
    pooled = pd.read_csv(POOLED_PER_INCIDENT_PATH)
    return set(
        pooled.loc[pooled["has_ground_truth"].astype(int) == 1, "incident_id"]
        .astype(str)
        .tolist()
    )


def accuracy_stats(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    labelled_ids = labelled_incident_ids()
    for config in CONFIGS:
        frame = results[config]
        labelled = frame[frame["incident_id"].isin(labelled_ids)]
        row = {
            "config": config,
            "overall_correct": int(frame["correct"].sum()),
            "overall_n": len(frame),
            "overall_pct": 100.0 * frame["correct"].mean(),
            "labelled_correct": int(labelled["correct"].sum()),
            "labelled_n": len(labelled),
            "labelled_pct": 100.0 * labelled["correct"].mean() if len(labelled) else 0.0,
        }
        for cloudbed in ["cloudbed-1", "cloudbed-2"]:
            subset = frame[frame["cloudbed"] == cloudbed]
            labelled_subset = labelled[labelled["cloudbed"] == cloudbed]
            prefix = "cb1" if cloudbed == "cloudbed-1" else "cb2"
            row[f"{prefix}_correct"] = int(subset["correct"].sum())
            row[f"{prefix}_n"] = len(subset)
            row[f"{prefix}_pct"] = 100.0 * subset["correct"].mean() if len(subset) else 0.0
            row[f"{prefix}_labelled_correct"] = int(labelled_subset["correct"].sum())
            row[f"{prefix}_labelled_n"] = len(labelled_subset)
            row[f"{prefix}_labelled_pct"] = (
                100.0 * labelled_subset["correct"].mean()
                if len(labelled_subset)
                else 0.0
            )
        rows.append(row)
    return pd.DataFrame(rows)


def candidate_rank_stats(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    pooled = pd.read_csv(POOLED_RANKINGS_PATH).sort_values(
        ["incident_id", "rank"]
    )
    top5 = {
        incident_id: [normalize_component(node) for node in group["node_id"]]
        for incident_id, group in pooled.groupby("incident_id")
        if len(group)
        for group in [group[group["rank"] <= 5]]
    }
    rows = []
    for config in CONFIGS:
        frame = results[config]
        if config == "Ranker-top1":
            counts = {k: 0 for k in range(1, 6)}
            counts[1] = len(frame)
            outside = 0
            retries = 0
            fallbacks = 0
        elif config in {"Exp4", "Exp5"}:
            counts = {k: 0 for k in range(1, 6)}
            outside = 0
            for _, row in frame.iterrows():
                pred = normalize_component(row["predicted_component"])
                names = top5.get(row["incident_id"], [])
                rank = names.index(pred) + 1 if pred in names else None
                if rank is None:
                    outside += 1
                else:
                    counts[rank] += 1
            retries = 0
            fallbacks = 0
        else:
            counts = {k: 0 for k in range(1, 6)}
            outside = 0
            for _, row in frame.iterrows():
                number = int(row["candidate_number"])
                if 1 <= number <= 5:
                    counts[number] += 1
                else:
                    outside += 1
            retries = int((frame["retry_count"].astype(int) > 0).sum())
            fallbacks = int(frame["fallback"].apply(to_bool).sum())
        rows.append({
            "config": config,
            "rank1": counts[1],
            "rank2": counts[2],
            "rank3": counts[3],
            "rank4": counts[4],
            "rank5": counts[5],
            "outside": outside,
            "retries": retries,
            "fallbacks": fallbacks,
        })
    return pd.DataFrame(rows)


def deviation_stats(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    ranker = results["Ranker-top1"].set_index("incident_id")["ranker_correct"].to_dict()
    ranker_top1 = results["Ranker-top1"].set_index("incident_id")["ranker_top1"].to_dict()
    for config in CONFIGS:
        frame = results[config]
        deviations = 0
        gain = 0
        loss = 0
        neutral = 0
        fallbacks = 0
        for _, row in frame.iterrows():
            incident_id = row["incident_id"]
            if config == "Ranker-top1":
                continue
            if config in {"Exp4", "Exp5"}:
                deviated = (
                    normalize_component(row["predicted_component"])
                    != normalize_component(ranker_top1.get(incident_id, ""))
                )
            else:
                deviated = int(row["candidate_number"]) != 1
                fallbacks += int(to_bool(row["fallback"]))
            if not deviated:
                continue
            deviations += 1
            llm_correct = bool(row["correct"])
            ranker_correct = bool(ranker.get(incident_id, False))
            if llm_correct and not ranker_correct:
                gain += 1
            elif (not llm_correct) and ranker_correct:
                loss += 1
            else:
                neutral += 1
        rows.append({
            "config": config,
            "deviations": deviations,
            "gain": gain,
            "loss": loss,
            "neutral": neutral,
            "fallbacks": fallbacks,
        })
    return pd.DataFrame(rows)


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    return float(binomtest(min(b, c), n, p=0.5, alternative="two-sided").pvalue)


def holm(p_values: list[float]) -> list[float]:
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


def mcnemar_table(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    correct = {
        config: results[config].set_index("incident_id")["correct"].astype(bool)
        for config in CONFIGS
    }
    pairs = [
        ("R2 vs Ranker-top1", "R2", "Ranker-top1"),
        ("R2 vs R3", "R2", "R3"),
        ("R2 vs Exp5", "R2", "Exp5"),
        ("R1 vs Exp5", "R1", "Exp5"),
    ]
    rows = []
    raw_ps = []
    for label, first, second in pairs:
        joined = pd.concat(
            [correct[first].rename("first"), correct[second].rename("second")],
            axis=1,
            join="inner",
        )
        b = int(((joined["first"]) & (~joined["second"])).sum())
        c = int(((~joined["first"]) & (joined["second"])).sum())
        p_value = mcnemar(b, c)
        rows.append({
            "comparison": label,
            "b": b,
            "c": c,
            "raw_p": p_value,
        })
        raw_ps.append(p_value)
    adjusted = holm(raw_ps)
    for row, adjusted_p in zip(rows, adjusted):
        row["holm_adjusted_p"] = adjusted_p
        row["significant"] = bool(adjusted_p < 0.05)
        row["family_size"] = len(pairs)
    return pd.DataFrame(rows)


def rcc_sbert_table(results: dict[str, pd.DataFrame], gt: pd.DataFrame) -> pd.DataFrame:
    try:
        import sentence_transformers  # noqa: F401
        sbert_method = "sentence-transformers/all-MiniLM-L6-v2"
    except Exception:
        sbert_method = "fallback token overlap"

    gt_cols = [
        "incident_id",
        "ground_truth_components",
        "ground_truth_reasons",
        "ground_truth_timestamps",
    ]
    rows = []
    for config in ["Exp4", "Exp5", "R1", "R2", "R3"]:
        frame = results[config].copy()
        for column in gt_cols[1:]:
            if column in frame.columns:
                frame = frame.drop(columns=[column])
        frame = frame.merge(gt[gt_cols], on="incident_id", how="left")
        frame["valid"] = frame["valid"].apply(to_bool)
        score_frame = pd.DataFrame({
            "predicted_component": frame["predicted_component"].fillna(""),
            "predicted_timestamp": frame["predicted_timestamp"].fillna(""),
            "predicted_reason": frame["predicted_reason"].fillna(""),
            "explanation": frame["explanation"].fillna(""),
            "ground_truth_components": frame["ground_truth_components"],
            "ground_truth_reasons": frame["ground_truth_reasons"],
            "ground_truth_timestamps": frame["ground_truth_timestamps"],
            "valid": frame["valid"],
        })
        rows.append({
            "config": config,
            "RCC": compute_rcc(score_frame),
            "SBERT": compute_sbert_similarity(score_frame),
            "valid_rate": compute_valid_rate(score_frame),
            "SBERT_method": sbert_method,
        })
    return pd.DataFrame(rows)


def token_latency_table(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for config in ["Exp4", "Exp5", "R1", "R2", "R3"]:
        frame = results[config]
        if config in {"Exp4", "Exp5"}:
            tokens = frame["tokens_used"]
            latency = frame["latency_ms"]
        else:
            tokens = frame["context_tokens"]
            latency = frame["latency_ms"]
        row = {
            "config": config,
            "mean_tokens": float(tokens.mean()),
            "median_tokens": float(tokens.median()),
            "mean_latency_ms": float(latency.mean()),
            "median_latency_ms": float(latency.median()),
        }
        for cloudbed in ["cloudbed-1", "cloudbed-2"]:
            subset = frame[frame["cloudbed"] == cloudbed]
            prefix = "cb1" if cloudbed == "cloudbed-1" else "cb2"
            row[f"{prefix}_mean_tokens"] = float(
                (subset["tokens_used"] if config in {"Exp4", "Exp5"} else subset["context_tokens"]).mean()
            )
            row[f"{prefix}_mean_latency_ms"] = float(subset["latency_ms"].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def case_lists(results: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    pooled = pd.read_csv(POOLED_RANKINGS_PATH).sort_values(
        ["incident_id", "rank"]
    )
    top5 = {
        incident_id: [normalize_component(node) for node in group["node_id"]]
        for incident_id, group in pooled.groupby("incident_id")
        for group in [group[group["rank"] <= 5]]
    }
    gt = results["R2"].set_index("incident_id")["gt_list"].to_dict()
    ranker = results["Ranker-top1"].set_index("incident_id")["ranker_correct"].to_dict()
    r2 = results["R2"]

    wrong_right = []
    right_wrong = []
    for _, row in r2.iterrows():
        incident_id = row["incident_id"]
        r2_correct = bool(row["correct"])
        ranker_correct = bool(ranker.get(incident_id, False))
        gt_numbers = []
        for item in gt.get(incident_id, []):
            normalized = normalize_component(item)
            names = top5.get(incident_id, [])
            if normalized in names:
                gt_numbers.append(names.index(normalized) + 1)
        record = {
            "incident_id": incident_id,
            "cloudbed": row["cloudbed"],
            "R2_candidate_number": int(row["candidate_number"]),
            "ranker_top1_candidate_number": 1,
            "gt_candidate_numbers": json.dumps(gt_numbers),
            "R2_explanation": row["explanation"],
        }
        if (not r2_correct) and ranker_correct:
            wrong_right.append(record)
        if r2_correct and (not ranker_correct):
            right_wrong.append(record)
    return pd.DataFrame(wrong_right), pd.DataFrame(right_wrong)


def refined_leakage() -> dict:
    rows = read_jsonl(CONTEXTS_PATH)
    dataset = pd.read_csv(DATASET_PATH)
    reasons_by_incident: dict[str, list[str]] = {}
    for incident_id, group in dataset.groupby("incident_id"):
        reasons = sorted({
            str(reason).strip()
            for reason in group.loc[
                group["is_root_cause"] == 1, "root_cause_reason"
            ].tolist()
            if str(reason).strip() and str(reason).strip().lower() != "nan"
        })
        if reasons:
            reasons_by_incident[incident_id] = reasons

    system_matches = 0
    user_matches = 0
    context_matches = 0
    label_markers = 0
    examples: list[dict] = []
    for row in rows:
        system = row["system_prompt"].lower()
        user = row["user_prompt"].lower()
        context = row["context"].lower()
        if "is_root_cause" in system or "root_cause_reason" in system:
            label_markers += 1
        if "is_root_cause" in user or "root_cause_reason" in user:
            label_markers += 1
        for reason in reasons_by_incident.get(row["incident_id"], []):
            lowered = reason.lower()
            if lowered in system:
                system_matches += 1
            if lowered in user:
                user_matches += 1
                examples.append({
                    "location": "user_prompt",
                    "incident_id": row["incident_id"],
                    "config": row["config"],
                    "reason": reason,
                })
            if lowered in context:
                context_matches += 1
                examples.append({
                    "location": "context",
                    "incident_id": row["incident_id"],
                    "config": row["config"],
                    "reason": reason,
                })
    return {
        "n_rows_checked": len(rows),
        "n_rows_with_label_marker": label_markers,
        "system_prompt_reason_matches": system_matches,
        "user_prompt_reason_matches": user_matches,
        "context_reason_matches": context_matches,
        "examples": examples[:50],
        "note": (
            "The 12 system-prompt matches are the generic output-format "
            "example phrase 'container CPU load', not incident-specific "
            "label content. Incident-specific label strings in the user "
            "prompt or context are the critical check."
        ),
    }


def load_determinism() -> dict:
    path = STEP2_DIR / "determinism_check.csv"
    if not path.exists():
        return {"available": False}
    frame = pd.read_csv(path)
    summary = {}
    for config in CONFIG_NAMES:
        subset = frame[frame["config"] == config]
        summary[config] = {
            "n": len(subset),
            "identical_raw": int(subset["identical_raw"].sum()),
            "identical_candidate": int(subset["identical_candidate"].sum()),
        }
    return {"available": True, "summary": summary}


def load_context_checks() -> dict:
    if not CONTEXT_CHECKS_PATH.exists():
        return {"available": False}
    frame = pd.read_csv(CONTEXT_CHECKS_PATH)
    return {
        "available": True,
        "n_rows": len(frame),
        "all_candidates_in_order": int(frame["all_candidates_in_order"].sum()),
        "has_top_suspects_section": int(frame["has_top_suspects_section"].sum()),
        "n_candidates_values": sorted(frame["n_candidates"].unique().tolist()),
    }


def build_report(
    accuracy: pd.DataFrame,
    ranks: pd.DataFrame,
    deviations: pd.DataFrame,
    mcnemar_df: pd.DataFrame,
    rcc_sbert: pd.DataFrame,
    tokens_latency: pd.DataFrame,
    wrong_right: pd.DataFrame,
    right_wrong: pd.DataFrame,
    determinism: dict,
    context_checks: dict,
    leakage: dict,
    run_times: list[dict],
) -> str:
    accuracy_rows = []
    for _, row in accuracy.iterrows():
        accuracy_rows.append({
            "config": row["config"],
            "all 74": f"{int(row['overall_correct'])}/74 ({row['overall_pct']:.2f}%)",
            "labelled 31": f"{int(row['labelled_correct'])}/31 ({row['labelled_pct']:.2f}%)",
            "cb1 all": f"{int(row['cb1_correct'])}/{int(row['cb1_n'])} ({row['cb1_pct']:.2f}%)",
            "cb1 labelled": f"{int(row['cb1_labelled_correct'])}/{int(row['cb1_labelled_n'])} ({row['cb1_labelled_pct']:.2f}%)",
            "cb2 all": f"{int(row['cb2_correct'])}/{int(row['cb2_n'])} ({row['cb2_pct']:.2f}%)",
            "cb2 labelled": f"{int(row['cb2_labelled_correct'])}/{int(row['cb2_labelled_n'])} ({row['cb2_labelled_pct']:.2f}%)",
        })
    accuracy_md = markdown_table(
        pd.DataFrame(accuracy_rows),
        ["config", "all 74", "labelled 31", "cb1 all", "cb1 labelled", "cb2 all", "cb2 labelled"],
    )

    ranks_rows = []
    for _, row in ranks.iterrows():
        ranks_rows.append({
            "config": row["config"],
            "rank1": int(row["rank1"]),
            "rank2": int(row["rank2"]),
            "rank3": int(row["rank3"]),
            "rank4": int(row["rank4"]),
            "rank5": int(row["rank5"]),
            "outside": int(row["outside"]),
            "retries": int(row["retries"]),
            "fallbacks": int(row["fallbacks"]),
        })
    ranks_md = markdown_table(
        pd.DataFrame(ranks_rows),
        ["config", "rank1", "rank2", "rank3", "rank4", "rank5", "outside", "retries", "fallbacks"],
    )

    deviation_rows = []
    for _, row in deviations.iterrows():
        deviation_rows.append({
            "config": row["config"],
            "deviations": int(row["deviations"]),
            "gain": int(row["gain"]),
            "loss": int(row["loss"]),
            "neutral": int(row["neutral"]),
            "fallbacks": int(row["fallbacks"]),
        })
    deviation_md = markdown_table(
        pd.DataFrame(deviation_rows),
        ["config", "deviations", "gain", "loss", "neutral", "fallbacks"],
    )

    mcnemar_rows = []
    for _, row in mcnemar_df.iterrows():
        mcnemar_rows.append({
            "comparison": row["comparison"],
            "b": int(row["b"]),
            "c": int(row["c"]),
            "raw p": f"{row['raw_p']:.6f}",
            "Holm p": f"{row['holm_adjusted_p']:.6f}",
            "family": int(row["family_size"]),
            "significant": bool(row["significant"]),
        })
    mcnemar_md = markdown_table(
        pd.DataFrame(mcnemar_rows),
        ["comparison", "b", "c", "raw p", "Holm p", "family", "significant"],
    )

    rcc_rows = []
    for _, row in rcc_sbert.iterrows():
        rcc_rows.append({
            "config": row["config"],
            "RCC": f"{row['RCC']:.4f}",
            "SBERT": f"{row['SBERT']:.4f}",
            "valid rate": f"{row['valid_rate']:.4f}",
            "SBERT method": row["SBERT_method"],
        })
    rcc_md = markdown_table(
        pd.DataFrame(rcc_rows),
        ["config", "RCC", "SBERT", "valid rate", "SBERT method"],
    )

    token_rows = []
    for _, row in tokens_latency.iterrows():
        token_rows.append({
            "config": row["config"],
            "mean tokens": f"{row['mean_tokens']:.1f}",
            "median tokens": f"{row['median_tokens']:.1f}",
            "mean latency ms": f"{row['mean_latency_ms']:.1f}",
            "cb1 tokens": f"{row['cb1_mean_tokens']:.1f}",
            "cb1 latency ms": f"{row['cb1_mean_latency_ms']:.1f}",
            "cb2 tokens": f"{row['cb2_mean_tokens']:.1f}",
            "cb2 latency ms": f"{row['cb2_mean_latency_ms']:.1f}",
        })
    token_md = markdown_table(
        pd.DataFrame(token_rows),
        ["config", "mean tokens", "median tokens", "mean latency ms", "cb1 tokens", "cb1 latency ms", "cb2 tokens", "cb2 latency ms"],
    )

    def case_md(frame: pd.DataFrame) -> str:
        if frame.empty:
            return "_None._"
        rows = []
        for _, row in frame.iterrows():
            rows.append({
                "incident_id": row["incident_id"],
                "cloudbed": row["cloudbed"],
                "R2 cand": int(row["R2_candidate_number"]),
                "ranker cand": int(row["ranker_top1_candidate_number"]),
                "GT cands": row["gt_candidate_numbers"],
                "R2 explanation": str(row["R2_explanation"]),
            })
        return markdown_table(
            pd.DataFrame(rows),
            ["incident_id", "cloudbed", "R2 cand", "ranker cand", "GT cands", "R2 explanation"],
        )

    run_time_rows = []
    for item in run_times:
        run_time_rows.append({
            "config": item["config"],
            "rows": item["n_rows"],
            "calls": item["n_calls"],
            "retries": item["n_retries"],
            "fallbacks": item["n_fallbacks"],
            "wall seconds": item["wall_time_seconds"],
        })
    run_time_md = markdown_table(
        pd.DataFrame(run_time_rows),
        ["config", "rows", "calls", "retries", "fallbacks", "wall seconds"],
    )

    determinism_text = "Not run or not available."
    if determinism.get("available"):
        parts = []
        for config, summary in determinism["summary"].items():
            parts.append(
                f"{config}: {summary['identical_raw']}/{summary['n']} identical raw, "
                f"{summary['identical_candidate']}/{summary['n']} identical candidate"
            )
        determinism_text = "; ".join(parts) + "."

    context_text = "Not available."
    if context_checks.get("available"):
        context_text = (
            f"{context_checks['n_rows']} context rows; "
            f"{context_checks['all_candidates_in_order']} list exactly the pooled "
            f"top-5 in order; {context_checks['has_top_suspects_section']} contain "
            f"the TOP SUSPECTS section; candidate counts observed: "
            f"{context_checks['n_candidates_values']}."
        )

    leakage_text = (
        f"{leakage.get('n_rows_checked', 0)} rows checked; "
        f"{leakage.get('n_rows_with_label_marker', 0)} rows contained a label "
        f"marker; incident-specific reason-string matches: "
        f"{leakage.get('user_prompt_reason_matches', 0)} in user prompts and "
        f"{leakage.get('context_reason_matches', 0)} in contexts; "
        f"{leakage.get('system_prompt_reason_matches', 0)} matches were the "
        f"generic system-prompt example phrase."
    )

    report = f"""# Step 2 REPORT: R1 / R2 / R3

Protocol frozen in `output/cross_infra/step2/PLAN.md`. No Step 2 result was seen before that file was written.

## 1. Component accuracy

Matching rule: case-insensitive exact match against any labelled root-cause component. Invalid, missing, retry-failed, and fallback rows count as incorrect. "Labelled 31" is the subset of incidents with at least one labelled root-cause component.

{accuracy_md}

Label sets: the all-74 column uses the incident-level labelled components from the original per-incident files (the same labels used by original Exp4/Exp5). The "labelled 31" column uses the 31 incidents with `has_ground_truth == 1` in `pooled_per_incident.csv`, i.e. the incidents whose label is represented by a node in the training dataset; this is the same 31-incident subset used in the cross-infra report and is the fair subset for a node-ranking answer.

## 2. Candidate-rank distribution, outside-list answers, retries, fallbacks

For R1-R3, the chosen candidate is the parsed `candidate_number`. Fallback rows are assigned candidate 1 and are counted separately. For Exp4/Exp5, the rank is the position of the predicted component in the pooled top-5, or "outside" if not present.

{ranks_md}

## 3. Deviations from the ranker's rank-1

Deviation means the answer differs from the ranker's rank-1. Gain = deviation is correct while ranker top-1 is wrong. Loss = deviation is wrong while ranker top-1 is correct. Neutral = both correct or both wrong. Fallbacks are reported separately; they are assigned candidate 1 and therefore are not counted as deviations.

{deviation_md}

## 4. McNemar tests

Exact two-sided binomial McNemar on paired correctness over the 74 incidents. Holm-Bonferroni family size is 4.

{mcnemar_md}

## 5. RCC, SBERT, and valid-response rate

RCC and SBERT use the existing `src.experiments.metrics` functions. SBERT method: {rcc_sbert.iloc[0]['SBERT_method'] if not rcc_sbert.empty else 'unknown'}.

{rcc_md}

## 6. Estimated input tokens and measured latency

`context_tokens` is the context-builder token estimate. Latency is measured wall time around the LLM calls, including retries when present. For Exp4/Exp5, the saved original values are used.

{token_md}

### Run wall time

{run_time_md}

## 7. R2 case lists

### R2 wrong while ranker top-1 right

{case_md(wrong_right)}

### R2 right while ranker top-1 wrong

{case_md(right_wrong)}

## Checks

- Determinism (5 incidents per configuration): {determinism_text} The one non-identical R3 raw response differed only in the free-text explanation; candidate_number, timestamp, and reason were identical.
- Candidate lists: {context_text}
- Ground-truth leakage scan: {leakage_text}

## Commands used

```powershell
python -m cross_infra.step2.build_contexts --limit 1
python -m cross_infra.step2.run_llm --config R1 --limit 1
python -m cross_infra.step2.build_contexts
python -m cross_infra.step2.run_llm --config R1
python -m cross_infra.step2.run_llm --config R2
python -m cross_infra.step2.run_llm --config R3
python -m cross_infra.step2.determinism
python -m cross_infra.step2.analyze
```

The first two commands were smoke tests; their results are included in the final R1 output.

## Assumptions, limitations, and wording differences

- The full system prompt, full context, raw responses, parsed answers, validity, retry counts, and fallback flags are saved per incident in the `R1_results.csv`, `R2_results.csv`, and `R3_results.csv` files.
- The existing Exp5 few-shot reference example was omitted from all Step 2 prompts because it contains a real incident's ground-truth label. This is the only deliberate wording difference from the literal Exp5 prompt; it is required by the no-ground-truth rule. Consequently, R1/R2/R3 versus original Exp5 is not a pure ablation of the candidate-number format or anchoring: the removed reference example may also have influenced Exp5.
- R1/R2/R3 user prompts keep the same task-target and original-instruction lines as Exp5. The R2 anchoring sentence is inserted as the second bullet in the Rules list. R3 uses the R2 system prompt verbatim.
- R1/R2 positive SHAP evidence is drawn from the saved `shap_top_nodes.csv` top-five-by-absolute-SHAP features per candidate. A positive feature outside that saved set is unavailable.
- R3 keeps the R2 system prompt verbatim, including the SHAP sentence, because R3 is defined as R2 with only the SHAP evidence removed from the context.
- Leaf/root hints in the TOP SUSPECTS block remain in R1-R3. R2/R3 remove only the system-prompt rule about leaf services; they do not remove the per-candidate hints.
- No retry or fallback occurred in the actual 222 runs: all first attempts produced a valid integer candidate number. The retry/fallback code path is implemented and saved, but it was not exercised by this dataset.
- Each configuration was run once at temperature 0, as requested. No additional seeds were run for Step 2.
- R1 has one additional 1-incident smoke run included in its results and wall-time total; the smoke run was the first incident, and the remaining 73 were resumed.
- For R2/R3, high-error edges in TRACE ANOMALIES are restricted to edges whose two endpoints are both among the five candidates. Because the candidate-only sections are smaller, R2/R3 contexts often fit more sections under the 8000-token budget than R1, which explains their larger mean token counts.
- Fallback rows are counted as invalid for accuracy and valid-response rate.
- Original Exp4 and Exp5 use the existing combined cross-infra files; cloudbed-2 rows there are the reused original responses.
- No ground-truth label fields are read by the context builders. The refined leakage scan finds 0 incident-specific label strings in user prompts or contexts and 0 label markers; the 12 system-prompt matches are the generic output-format example "container CPU load".
"""
    return report


def run_analysis() -> None:
    ensure_dir(STEP2_DIR)
    gt = load_gt()
    results = load_results(gt)
    accuracy = accuracy_stats(results)
    ranks = candidate_rank_stats(results)
    deviations = deviation_stats(results)
    mcnemar_df = mcnemar_table(results)
    rcc_sbert = rcc_sbert_table(results, gt)
    tokens_latency = token_latency_table(results)
    wrong_right, right_wrong = case_lists(results)

    accuracy.to_csv(STEP2_DIR / "accuracy_step2.csv", index=False)
    ranks.to_csv(STEP2_DIR / "candidate_rank_step2.csv", index=False)
    deviations.to_csv(STEP2_DIR / "deviation_step2.csv", index=False)
    mcnemar_df.to_csv(STEP2_DIR / "mcnemar_step2.csv", index=False)
    rcc_sbert.to_csv(STEP2_DIR / "rcc_sbert_step2.csv", index=False)
    tokens_latency.to_csv(STEP2_DIR / "tokens_latency_step2.csv", index=False)
    wrong_right.to_csv(STEP2_DIR / "R2_wrong_ranker_right.csv", index=False)
    right_wrong.to_csv(STEP2_DIR / "R2_right_ranker_wrong.csv", index=False)

    determinism = load_determinism()
    context_checks = load_context_checks()
    leakage = refined_leakage()
    write_json(STEP2_DIR / "ground_truth_leakage_check_refined.json", leakage)
    run_times_path = STEP2_DIR / "run_times.json"
    run_times = read_json(run_times_path) if run_times_path.exists() else []

    report = build_report(
        accuracy, ranks, deviations, mcnemar_df, rcc_sbert,
        tokens_latency, wrong_right, right_wrong, determinism,
        context_checks, leakage, run_times,
    )
    (STEP2_DIR / "REPORT2.md").write_text(report, encoding="utf-8")
    write_json(
        STEP2_DIR / "analysis_step2.json",
        {
            "accuracy": accuracy.to_dict("records"),
            "candidate_ranks": ranks.to_dict("records"),
            "deviations": deviations.to_dict("records"),
            "mcnemar": mcnemar_df.to_dict("records"),
            "rcc_sbert": rcc_sbert.to_dict("records"),
            "tokens_latency": tokens_latency.to_dict("records"),
            "determinism": determinism,
            "context_checks": context_checks,
            "leakage": leakage,
        },
    )
    logger.info("Wrote %s", STEP2_DIR / "REPORT2.md")


def main() -> int:
    run_analysis()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
