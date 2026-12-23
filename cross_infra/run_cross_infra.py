from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from cross_infra.analysis import run_analysis
from cross_infra.config import (
    CROSS_DIR,
    DATASET_PATH,
    FOLDS,
    LLM_MAX_TOKENS,
    LLM_MODEL,
    LLM_TEMPERATURE,
    load_project_config,
)
from cross_infra.llm_runner import run_llm_rerun
from cross_infra.ranking import run_ranking, write_json
from src.utils.io_utils import ensure_dir
from src.utils.log_utils import setup_logger

logger = setup_logger("cross_infra", level="INFO")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the cross-infrastructure out-of-sample evaluation"
    )
    parser.add_argument("--skip-ranking", action="store_true", default=False)
    parser.add_argument("--skip-llm", action="store_true", default=False)
    parser.add_argument("--skip-report", action="store_true", default=False)
    parser.add_argument("--optional-seeds", nargs="*", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true", default=False)
    return parser.parse_args(argv)


def log_run(message: str) -> None:
    ensure_dir(CROSS_DIR)
    path = CROSS_DIR / "run_log.txt"
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(
            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}\n"
        )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    ensure_dir(CROSS_DIR)
    command = "python -m cross_infra.run_cross_infra " + " ".join(sys.argv[1:])
    log_run(f"START {command}")
    logger.info("Command: %s", command)

    protocol = {
        "folds": FOLDS,
        "model_type": "random_forest",
        "tuning": True,
        "drop_zero_importance": True,
        "cv_folds": 5,
        "seed": 42,
        "llm_model": LLM_MODEL,
        "llm_temperature": LLM_TEMPERATURE,
        "llm_max_tokens": LLM_MAX_TOKENS,
        "llm_token_budget": 4000,
        "llm_top_k": 5,
        "note": "Protocol fixed before running; no tuning after seeing results.",
    }
    write_json(CROSS_DIR / "protocol.json", protocol)

    base_config = load_project_config()

    if not args.skip_ranking:
        logger.info("STEP 1: cross-infrastructure ranking")
        dataset = pd.read_csv(DATASET_PATH)
        ranking_result = run_ranking(dataset, base_config)
        checks = ranking_result["checks"]
        logger.info(
            "Pooled check: %d incidents, %d node rows, passed=%s",
            checks["n_incidents"], checks["n_node_rows"], checks["passed"],
        )
        for fold in ["A", "B"]:
            split = ranking_result["folds"][fold]["split_check"]
            logger.info(
                "Fold %s: train=%s (%d incidents, %d rows), rank=%s "
                "(%d incidents, %d rows), incident_overlap=%d, node_overlap=%d",
                fold,
                split["train_cloudbed"], split["n_train_incidents"],
                split["n_train_node_rows"],
                split["rank_cloudbed"], split["n_rank_incidents"],
                split["n_rank_node_rows"],
                split["incident_overlap_count"],
                split["node_row_overlap_count"],
            )
            logger.info(
                "Fold %s train incident IDs: %s",
                fold, ", ".join(split["train_incidents"]),
            )
            logger.info(
                "Fold %s rank incident IDs: %s",
                fold, ", ".join(split["rank_incidents"]),
            )
        log_run(
            f"RANKING pooled_incidents={checks['n_incidents']} "
            f"pooled_rows={checks['n_node_rows']} passed={checks['passed']}"
        )
    else:
        logger.info("Skipping ranking step")

    if not args.skip_llm:
        logger.info("STEP 2: LLM rerun for cloudbed-1 Exp4/Exp5")
        llm_summary = run_llm_rerun(
            base_config,
            optional_seeds=args.optional_seeds,
            resume=not args.no_resume,
        )
        for run in llm_summary["runs"]:
            logger.info(
                "LLM run: %s seed=%s rows=%d elapsed=%.2f min",
                run["experiment"], run["seed"], run["n_rows"],
                run["elapsed_minutes"],
            )
        log_run(f"LLM summary written: {llm_summary}")
    else:
        logger.info("Skipping LLM step")

    if not args.skip_report:
        logger.info("STEP 3: analysis and report")
        run_analysis()
        logger.info("Report written to %s", CROSS_DIR / "REPORT.md")
        log_run("REPORT written")

    log_run(f"END {command}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
