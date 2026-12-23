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
    STEP2_DIR,
    llm_client,
    read_jsonl,
    write_json,
)
from src.llm.parser import ResponseParser
from src.utils.io_utils import ensure_dir
from src.utils.log_utils import setup_logger

logger = setup_logger("step2_llm", level="INFO")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=CONFIG_NAMES + ["all"], default="all")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true", default=False)
    return parser.parse_args(argv)


def parse_candidate_number(parsed: dict) -> tuple[int | None, str]:
    if not isinstance(parsed, dict):
        return None, "parsed_not_dict"
    if "candidate_number" not in parsed:
        return None, "missing_candidate_number"
    raw = parsed.get("candidate_number")
    if isinstance(raw, bool):
        return None, "candidate_number_bool"
    if isinstance(raw, int):
        number = raw
    elif isinstance(raw, float):
        if not raw.is_integer():
            return None, f"candidate_number_not_integer:{raw}"
        number = int(raw)
    elif isinstance(raw, str):
        text = raw.strip()
        if not text.isdigit():
            return None, f"candidate_number_not_numeric:{raw!r}"
        number = int(text)
    else:
        return None, f"candidate_number_unsupported:{type(raw).__name__}"
    if number < 1 or number > 5:
        return None, f"candidate_number_out_of_range:{number}"
    return number, ""


def call_and_parse(
    client,
    system_prompt: str,
    user_prompt: str,
) -> tuple[str, dict, int | None, str, float]:
    started = time.perf_counter()
    try:
        raw = client.complete(system_prompt, user_prompt, json_mode=True)
        error_prefix = ""
    except Exception as exc:
        raw = ""
        error_prefix = f"api_exception:{type(exc).__name__}:{exc}"
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    parsed = ResponseParser.parse(raw) if raw else {}
    number, error = parse_candidate_number(parsed)
    if error_prefix:
        error = error_prefix + (f";{error}" if error else "")
    return raw, parsed, number, error, latency_ms


def resolve_result(
    client,
    row: dict,
) -> dict:
    system_prompt = row["system_prompt"]
    user_prompt = row["user_prompt"]
    candidates = json.loads(row["candidate_names"])

    raw1, parsed1, number1, error1, latency1 = call_and_parse(
        client, system_prompt, user_prompt
    )
    retry_count = 0
    raw2, parsed2, number2, error2, latency2 = "", {}, None, "", 0.0

    if number1 is None:
        retry_count = 1
        raw2, parsed2, number2, error2, latency2 = call_and_parse(
            client, system_prompt, user_prompt
        )

    if number1 is not None:
        final_number = number1
        final_parsed = parsed1
        final_error = error1
        final_raw = raw1
        valid = True
        fallback = False
    elif number2 is not None:
        final_number = number2
        final_parsed = parsed2
        final_error = error2
        final_raw = raw2
        valid = True
        fallback = False
    else:
        final_number = 1
        final_parsed = parsed2 if isinstance(parsed2, dict) else {}
        final_error = error2 or error1
        final_raw = raw2
        valid = False
        fallback = True

    predicted_component = candidates[final_number - 1]
    notes: list[str] = []
    if not final_parsed.get("timestamp"):
        notes.append("missing_timestamp")
    if not final_parsed.get("reason"):
        notes.append("missing_reason")
    if not final_parsed.get("explanation"):
        notes.append("missing_explanation")

    return {
        "raw_response_attempt1": raw1,
        "raw_response_attempt2": raw2,
        "raw_response_final": final_raw,
        "parsed_attempt1": json.dumps(parsed1, ensure_ascii=False),
        "parsed_attempt2": json.dumps(parsed2, ensure_ascii=False),
        "parsed_answer": json.dumps(final_parsed, ensure_ascii=False),
        "candidate_number": int(final_number),
        "predicted_component": predicted_component,
        "predicted_timestamp": str(final_parsed.get("timestamp", "") or ""),
        "predicted_reason": str(final_parsed.get("reason", "") or ""),
        "explanation": str(final_parsed.get("explanation", "") or ""),
        "valid": bool(valid),
        "fallback": bool(fallback),
        "retry_count": int(retry_count),
        "validation_errors": json.dumps(
            [] if valid else [final_error], ensure_ascii=False
        ),
        "validation_notes": json.dumps(notes, ensure_ascii=False),
        "first_attempt_error": error1,
        "retry_attempt_error": error2,
        "latency_attempt1_ms": latency1,
        "latency_attempt2_ms": latency2,
        "latency_ms": round(latency1 + latency2, 2),
    }


def append_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    frame = pd.DataFrame(rows)
    header = not path.exists()
    frame.to_csv(path, mode="a", header=header, index=False)


def run_config(config_name: str, rows: list[dict], args: argparse.Namespace) -> dict:
    ensure_dir(STEP2_DIR)
    output_path = STEP2_DIR / f"{config_name}_results.csv"
    existing_ids: set[str] = set()
    if output_path.exists() and not args.no_resume:
        existing = pd.read_csv(output_path)
        existing_ids = set(existing["incident_id"].astype(str).tolist())
        logger.info(
            "Resuming %s with %d completed incidents",
            config_name, len(existing_ids),
        )
    elif args.no_resume and output_path.exists():
        output_path.unlink()

    selected = [row for row in rows if row["config"] == config_name]
    selected.sort(key=lambda row: row["incident_id"])
    if args.limit:
        selected = selected[: args.limit]

    client = llm_client()
    start = time.perf_counter()
    completed = 0
    calls = 0
    retries = 0
    fallbacks = 0

    for row in selected:
        if row["incident_id"] in existing_ids:
            continue
        result = resolve_result(client, row)
        calls += 2 if result["retry_count"] else 1
        retries += int(result["retry_count"] > 0)
        fallbacks += int(result["fallback"])
        output_row = {
            "incident_id": row["incident_id"],
            "cloudbed": row["cloudbed"],
            "config": config_name,
            "candidate_1": row["candidate_1"],
            "candidate_2": row["candidate_2"],
            "candidate_3": row["candidate_3"],
            "candidate_4": row["candidate_4"],
            "candidate_5": row["candidate_5"],
            "candidate_names": row["candidate_names"],
            "candidate_probs": row["candidate_probs"],
            "candidate_numbers": row["candidate_numbers"],
            "task_type": row["task_type"],
            "task_target": row["task_target"],
            "original_instruction": row["original_instruction"],
            "system_prompt": row["system_prompt"],
            "user_prompt": row["user_prompt"],
            "context": row["context"],
            "context_tokens": row["context_tokens"],
            "latency_attempt1_ms": result["latency_attempt1_ms"],
            "latency_attempt2_ms": result["latency_attempt2_ms"],
            "run_wall_time_seconds": round(time.perf_counter() - start, 2),
            **{key: value for key, value in result.items()
               if key not in {"latency_attempt1_ms", "latency_attempt2_ms"}},
        }
        append_csv(output_path, [output_row])
        completed += 1
        logger.info(
            "%s %s candidate=%s valid=%s retry=%s fallback=%s",
            config_name,
            row["incident_id"],
            output_row["candidate_number"],
            output_row["valid"],
            output_row["retry_count"],
            output_row["fallback"],
        )

    elapsed = round(time.perf_counter() - start, 2)
    summary = {
        "config": config_name,
        "n_rows": len(selected),
        "n_completed_this_invocation": completed,
        "n_existing": len(existing_ids),
        "n_calls": calls,
        "n_retries": retries,
        "n_fallbacks": fallbacks,
        "wall_time_seconds": elapsed,
    }
    logger.info("Finished %s in %.1f seconds: %s", config_name, elapsed, summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows = read_jsonl(CONTEXTS_PATH)
    if not rows:
        raise SystemExit(
            "No contexts found. Run python -m cross_infra.step2.build_contexts first."
        )
    configs = CONFIG_NAMES if args.config == "all" else [args.config]
    summaries = []
    for config_name in configs:
        summaries.append(run_config(config_name, rows, args))
    existing_summary_path = STEP2_DIR / "run_times.json"
    previous = []
    if existing_summary_path.exists():
        with open(existing_summary_path, "r", encoding="utf-8") as handle:
            previous = json.load(handle)
    previous = [item for item in previous if item["config"] not in {s["config"] for s in summaries}]
    write_json(existing_summary_path, previous + summaries)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
