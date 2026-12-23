"""Run the ranked LLM experiments (Exp4 no SHAP, Exp5 + SHAP) on all 74 incidents.

Each incident is ranked by the model that never saw its cloudbed (fold A ranks
cloudbed-2, fold B ranks cloudbed-1), so every response is out-of-sample.
Unlike ``llm_runner.run_llm_rerun`` nothing is reused from earlier runs, which is
required once labels or contexts change.

Usage:
    python -m cross_infra.llm_both_folds
    python -m cross_infra.llm_both_folds --limit 3        # smoke test
    python -m cross_infra.llm_both_folds --no-resume
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any

import pandas as pd

from cross_infra.config import (
    CROSS_DIR,
    DATASET_PATH,
    FOLDS,
    load_project_config,
)
from cross_infra.llm_runner import (
    LLM_TOKEN_BUDGET,
    build_graphs,
    experiment_inputs,
    make_llm,
    write_json,
)
from src.data.canonicalizer import ComponentCanonicalizer
from src.data.incident_extractor import IncidentExtractor
from src.data.loader import TelemetryLoader
from src.graph.builder import EvidenceGraphBuilder
from src.llm.context_builder import LLMContextBuilder
from src.llm.explainer import RCAExplainer
from src.llm.parser import ResponseParser
from src.ranking.ranker import EvidenceRanker
from src.utils.io_utils import ensure_dir
from src.utils.log_utils import setup_logger

logger = setup_logger("llm_both_folds", level="INFO")

EXPERIMENTS = ["Exp4_ranked_no_shap", "Exp5_ranked_shap"]
OUT_DIR = CROSS_DIR / "llm_both_folds"


def _incidents_for(config, dataset: pd.DataFrame, cloudbed: str, limit: int | None):
    canonicalizer = ComponentCanonicalizer(config.paths.dataset_root)
    extractor = IncidentExtractor(
        dataset_root=config.paths.dataset_root,
        pre_window_minutes=config.preprocessing.pre_window_minutes,
        cloudbeds=config.preprocessing.cloudbeds,
        dates=config.preprocessing.incident_dates,
        canonicalizer=canonicalizer,
    )
    ids = set(dataset.loc[dataset["cloudbed"] == cloudbed, "incident_id"])
    incidents = sorted(
        (i for i in extractor.extract() if i.trace_available and i.incident_id in ids),
        key=lambda i: i.incident_id,
    )
    if len(incidents) != len(ids):
        raise RuntimeError(f"Incident mismatch for {cloudbed}: {len(incidents)} vs {len(ids)}")
    if limit:
        incidents = incidents[:limit]
    return incidents, TelemetryLoader(config.paths.dataset_root), EvidenceGraphBuilder(canonicalizer)


def _run_one(experiment, fold, incidents, graphs, ranker, resume) -> pd.DataFrame:
    path = OUT_DIR / f"{experiment}_fold{fold}.csv"
    rows: list[dict[str, Any]] = []
    done: set[str] = set()
    if resume and path.exists():
        prev = pd.read_csv(path)
        rows = prev.to_dict("records")
        done = set(prev["incident_id"].astype(str))
        logger.info("Resuming %s fold %s with %d done", experiment, fold, len(done))

    explainer = RCAExplainer(
        context_builder=LLMContextBuilder(token_budget=LLM_TOKEN_BUDGET),
        llm=make_llm(None),
        parser=ResponseParser(),
    )
    snippet_builder = LLMContextBuilder(token_budget=LLM_TOKEN_BUDGET)

    for incident in incidents:
        if incident.incident_id in done:
            continue
        graph = graphs[incident.incident_id]
        ranked, shap_data = experiment_inputs(experiment, graph, ranker)
        context, _ = snippet_builder.build_context(graph, ranked_nodes=ranked, shap_data=shap_data)
        result = explainer.explain(
            graph,
            ranked_nodes=ranked,
            incident=incident,
            original_instruction=(
                incident.original_instructions[0] if incident.original_instructions else None
            ),
            shap_data=shap_data,
        )
        result["context_snippet"] = context[:200]
        result["experiment"] = experiment
        result["model_fold"] = fold
        result["reused"] = False
        rows.append(result)
        pd.DataFrame(rows).to_csv(path, index=False)
        logger.info("%s fold %s %s (%d/%d)", experiment, fold,
                    incident.incident_id, len(rows), len(incidents))

    frame = pd.DataFrame(rows).sort_values("incident_id", kind="stable").reset_index(drop=True)
    frame.to_csv(path, index=False)
    return frame


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="incidents per fold (smoke test)")
    parser.add_argument("--no-resume", action="store_true", default=False)
    args = parser.parse_args(argv)

    ensure_dir(OUT_DIR)
    config = load_project_config()
    dataset = pd.read_csv(DATASET_PATH)

    per_experiment: dict[str, list[pd.DataFrame]] = {e: [] for e in EXPERIMENTS}
    summary: dict[str, Any] = {"runs": []}
    for fold, spec in FOLDS.items():
        cloudbed = spec["rank"]
        model_dir = CROSS_DIR / f"fold_{fold}" / "models"
        ranker = EvidenceRanker(
            model_dir / "evidence_ranker.joblib",
            model_dir / "feature_scaler.joblib",
            shap_path=model_dir / "shap_explainer.joblib",
        )
        incidents, loader, builder = _incidents_for(config, dataset, cloudbed, args.limit)
        logger.info("Fold %s: ranking %d %s incidents (trained on %s)",
                    fold, len(incidents), cloudbed, spec["train"])
        graphs = build_graphs(incidents, loader, builder)
        for experiment in EXPERIMENTS:
            start = time.perf_counter()
            frame = _run_one(experiment, fold, incidents, graphs, ranker, not args.no_resume)
            per_experiment[experiment].append(frame)
            summary["runs"].append({
                "experiment": experiment, "fold": fold, "cloudbed": cloudbed,
                "n_rows": int(len(frame)),
                "elapsed_minutes": round((time.perf_counter() - start) / 60, 2),
            })

    for experiment, frames in per_experiment.items():
        combined = pd.concat(frames, ignore_index=True, sort=False)
        combined["cloudbed"] = combined["incident_id"].astype(str).str.split("_").str[0]
        combined["llm_seed"] = "none"
        combined = combined.sort_values("incident_id", kind="stable").reset_index(drop=True)
        if not args.limit:
            combined.to_csv(CROSS_DIR / f"combined_{experiment}.csv", index=False)
    write_json(OUT_DIR / "summary.json", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
