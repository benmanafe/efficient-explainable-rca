from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import pandas as pd

from cross_infra.step2.common import (
    CONFIG_NAMES,
    CONTEXTS_PATH,
    CONTEXT_CHECKS_PATH,
    LEAKAGE_PATH,
    STEP2_DIR,
    append_jsonl,
    build_candidate_lists,
    existing_pairs,
    load_dataset,
    load_pooled_rankings,
    load_project,
    load_shap_evidence,
    prepare_incidents,
    read_jsonl,
    shap_for_incident,
    task_type_value,
    write_json,
)
from cross_infra.step2.context_builder_variants import builder_for
from cross_infra.step2.prompts_variants import (
    build_user_prompt,
    system_prompt,
    task_target,
)
from src.utils.io_utils import ensure_dir
from src.utils.log_utils import setup_logger

logger = setup_logger("step2_contexts", level="INFO")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true", default=False)
    return parser.parse_args(argv)


def append_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    frame = pd.DataFrame(rows)
    header = not path.exists()
    frame.to_csv(path, mode="a", header=header, index=False)


def context_check_row(
    incident_id: str,
    config: str,
    candidates: list[tuple[str, float, int]],
    context: str,
) -> dict:
    names = [name for name, _, _ in candidates]
    expected = [f"  {rank}. {name}" for rank, (name, _, _) in enumerate(candidates, start=1)]
    return {
        "incident_id": incident_id,
        "config": config,
        "n_candidates": len(candidates),
        "candidate_names": json.dumps(names),
        "has_top_suspects_section": "=== TOP SUSPECTS ===" in context,
        "all_candidates_in_order": all(entry in context for entry in expected),
    }


def run(args: argparse.Namespace) -> None:
    ensure_dir(STEP2_DIR)
    start = time.perf_counter()
    config, dataset = load_project()
    pooled = load_pooled_rankings()
    candidates = build_candidate_lists(pooled)
    fold_by_incident = (
        pooled.groupby("incident_id")["model_fold"].first().to_dict()
    )
    shap_evidence = load_shap_evidence()
    incidents, _, loader, graph_builder = prepare_incidents(config, dataset)

    if args.limit:
        incidents = incidents[: args.limit]

    existing_rows = [] if args.no_resume else read_jsonl(CONTEXTS_PATH)
    done = existing_pairs(existing_rows, ("incident_id", "config"))
    checks: list[dict] = []
    processed = 0

    for incident in incidents:
        missing_configs = [
            name for name in CONFIG_NAMES
            if (incident.incident_id, name) not in done
        ]
        if not missing_configs:
            continue

        telemetry = loader.get_telemetry_window(incident)
        graph = graph_builder.build(incident, telemetry)
        ordered = candidates[incident.incident_id]
        ranked = [(node_id, prob) for node_id, prob, _ in ordered]
        shap_data = shap_for_incident(
            shap_evidence, incident.incident_id, ordered
        )
        task_type = task_type_value(incident)
        instruction = (
            incident.original_instructions[0]
            if incident.original_instructions
            else None
        )

        rows: list[dict] = []
        for config_name in missing_configs:
            builder = builder_for(config_name)
            context, tokens = builder.build_context(
                graph,
                ranked_nodes=ranked,
                shap_data=shap_data if config_name != "R3" else None,
            )
            system = system_prompt(config_name)
            user = build_user_prompt(context, task_type, instruction)
            row = {
                "incident_id": incident.incident_id,
                "cloudbed": incident.cloudbed,
                "config": config_name,
                "candidate_names": json.dumps([name for name, _, _ in ordered]),
                "candidate_probs": json.dumps([prob for _, prob, _ in ordered]),
                "candidate_numbers": json.dumps([rank for _, _, rank in ordered]),
                "candidate_1": ordered[0][0],
                "candidate_2": ordered[1][0],
                "candidate_3": ordered[2][0],
                "candidate_4": ordered[3][0],
                "candidate_5": ordered[4][0],
                "task_type": task_type.value,
                "task_target": task_target(task_type),
                "original_instruction": instruction or "",
                "system_prompt": system,
                "user_prompt": user,
                "context": context,
                "context_tokens": tokens,
                "n_graph_nodes": len(graph.nodes),
                "n_graph_edges": len(graph.edges),
                "model_fold": fold_by_incident.get(incident.incident_id, ""),
            }
            rows.append(row)
            checks.append(
                context_check_row(
                    incident.incident_id, config_name, ordered, context
                )
            )

        append_jsonl(CONTEXTS_PATH, rows)
        append_csv(CONTEXT_CHECKS_PATH, checks[-len(rows):])
        processed += 1
        logger.info(
            "Built contexts for %s (%d/%d incidents this invocation)",
            incident.incident_id, processed, len(incidents),
        )

    all_rows = read_jsonl(CONTEXTS_PATH)
    logger.info("Context rows available: %d", len(all_rows))

    leakage = ground_truth_leakage_check(all_rows, dataset)
    write_json(LEAKAGE_PATH, leakage)
    write_json(
        STEP2_DIR / "context_build_summary.json",
        {
            "n_context_rows": len(all_rows),
            "n_incidents": len({row["incident_id"] for row in all_rows}),
            "configs": CONFIG_NAMES,
            "wall_time_seconds": round(time.perf_counter() - start, 2),
            "leakage_check": leakage,
        },
    )
    logger.info(
        "Context generation complete in %.1f seconds",
        time.perf_counter() - start,
    )


def ground_truth_leakage_check(
    rows: list[dict],
    dataset: pd.DataFrame,
) -> dict:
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

    matches: list[dict] = []
    label_markers = 0
    for row in rows:
        prompt = row["system_prompt"] + "\n" + row["user_prompt"]
        lowered = prompt.lower()
        if "is_root_cause" in lowered or "root_cause_reason" in lowered:
            label_markers += 1
        for reason in reasons_by_incident.get(row["incident_id"], []):
            if reason.lower() in lowered:
                matches.append({
                    "incident_id": row["incident_id"],
                    "config": row["config"],
                    "matched_reason": reason,
                })

    return {
        "n_rows_checked": len(rows),
        "n_rows_with_label_marker": label_markers,
        "n_reason_string_matches": len(matches),
        "reason_string_matches": matches[:50],
        "note": (
            "Reason-string matches may be coincidental telemetry text; the "
            "context builder does not read label fields. Label markers "
            "is_root_cause/root_cause_reason must be zero."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
