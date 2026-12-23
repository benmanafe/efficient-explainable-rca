"""Exp. 1 (raw telemetry, no graph, no ranking) on all 74 incidents.

The raw-telemetry context is passed to the LLM verbatim (``context_override``).
The earlier Exp. 1 run never sent it: ``RCAExplainer.explain`` rebuilt the graph
context, so Exp. 1 was effectively Exp. 2. LLM settings match the other runs
(cross_infra.config: llama3.1:8b-instruct-q4_K_M, temperature 0, num_ctx 12288).

Usage:
    python -m cross_infra.llm_exp1_raw --limit 2     # smoke test
    python -m cross_infra.llm_exp1_raw
"""

from __future__ import annotations

import argparse
import sys
import time

import pandas as pd

from cross_infra.config import CROSS_DIR, DATASET_PATH, load_project_config
from cross_infra.llm_runner import build_graphs, make_llm
from cross_infra.llm_both_folds import _incidents_for
from src.experiments.runner import ExperimentRunner
from src.llm.context_builder import LLMContextBuilder
from src.llm.explainer import RCAExplainer
from src.llm.parser import ResponseParser
from src.utils.io_utils import ensure_dir
from src.utils.log_utils import setup_logger

logger = setup_logger("llm_exp1_raw", level="INFO")

TOKEN_BUDGET = 8000
OUT_DIR = CROSS_DIR / "llm_exp1"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="incidents per cloudbed (smoke test)")
    ap.add_argument("--no-resume", action="store_true", default=False)
    ap.add_argument("--variant", choices=["naive", "balanced"], default="naive",
                    help="naive: first rows of each table; balanced: even rows per component")
    args = ap.parse_args(argv)
    build_raw = (ExperimentRunner._build_raw_context_balanced if args.variant == "balanced"
                 else ExperimentRunner._build_raw_context)
    suffix = "" if args.variant == "naive" else "_balanced"

    ensure_dir(OUT_DIR)
    path = OUT_DIR / (f"Exp1_raw_telemetry{suffix}_smoke.csv" if args.limit
                      else f"Exp1_raw_telemetry{suffix}.csv")
    config = load_project_config()
    dataset = pd.read_csv(DATASET_PATH)

    rows: list[dict] = []
    done: set[str] = set()
    if not args.no_resume and path.exists():
        prev = pd.read_csv(path)
        rows, done = prev.to_dict("records"), set(prev["incident_id"].astype(str))
        logger.info("Resuming with %d done", len(done))

    explainer = RCAExplainer(
        context_builder=LLMContextBuilder(token_budget=TOKEN_BUDGET),
        llm=make_llm(None),
        parser=ResponseParser(),
    )
    t0 = time.perf_counter()
    for cloudbed in ["cloudbed-1", "cloudbed-2"]:
        incidents, loader, builder = _incidents_for(config, dataset, cloudbed, args.limit)
        for n, incident in enumerate(incidents, 1):
            if incident.incident_id in done:
                continue
            telemetry = loader.get_telemetry_window(incident)
            graph = builder.build(incident, telemetry)  # only used for answer validation
            context = build_raw(telemetry, TOKEN_BUDGET)
            result = explainer.explain(
                graph,
                ranked_nodes=None,
                incident=incident,
                original_instruction=(
                    incident.original_instructions[0] if incident.original_instructions else None
                ),
                context_override=context,
            )
            result["context_snippet"] = context[:200]
            result["experiment"] = f"Exp1_raw_telemetry{suffix}"
            result["cloudbed"] = cloudbed
            rows.append(result)
            pd.DataFrame(rows).to_csv(path, index=False)
            logger.info("%s %s (%d/%d) tokens=%s", cloudbed, incident.incident_id,
                        n, len(incidents), result["tokens_used"])
    frame = pd.DataFrame(rows).sort_values("incident_id", kind="stable").reset_index(drop=True)
    frame.to_csv(path, index=False)
    logger.info("Done: %d rows in %.1f min -> %s", len(frame), (time.perf_counter() - t0) / 60, path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
