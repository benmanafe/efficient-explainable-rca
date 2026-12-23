from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from cross_infra.config import (
    CROSS_DIR,
    DATASET_PATH,
    EXISTING_RESULTS_DIR,
    build_llm_config,
    load_project_config,
)
from src.config import Config
from src.data.canonicalizer import ComponentCanonicalizer
from src.data.incident_extractor import IncidentExtractor
from src.data.loader import TelemetryLoader
from src.graph.builder import EvidenceGraphBuilder

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STEP2_DIR = CROSS_DIR / "step2"
CONTEXTS_PATH = STEP2_DIR / "contexts.jsonl"
CONTEXT_CHECKS_PATH = STEP2_DIR / "context_checks.csv"
LEAKAGE_PATH = STEP2_DIR / "ground_truth_leakage_check.json"
POOLED_RANKINGS_PATH = CROSS_DIR / "pooled_rankings.csv"
POOLED_PER_INCIDENT_PATH = CROSS_DIR / "pooled_per_incident.csv"
FOLD_SHAP_PATHS = [
    CROSS_DIR / "fold_A" / "shap_top_nodes.csv",
    CROSS_DIR / "fold_B" / "shap_top_nodes.csv",
]
EXP4_PATH = CROSS_DIR / "combined_Exp4_ranked_no_shap.csv"
EXP5_PATH = CROSS_DIR / "combined_Exp5_ranked_shap.csv"

CONFIG_NAMES = ["R1", "R2", "R3"]


def ensure_step2() -> None:
    STEP2_DIR.mkdir(parents=True, exist_ok=True)


def normalize_component(value: Any) -> str:
    return str(value).strip().lower()


def parse_gt(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(x) for x in value]
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            return [str(x) for x in (parsed if isinstance(parsed, list) else [parsed])]
        except Exception:
            pass
    return [part.strip() for part in text.split(",") if part.strip()]


def to_bool(value: Any) -> bool:
    if isinstance(value, (bool,)):
        return bool(value)
    if isinstance(value, (int,)):
        return bool(value)
    if isinstance(value, float):
        return (not math.isnan(value)) and bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    return False


def load_pooled_rankings() -> pd.DataFrame:
    frame = pd.read_csv(POOLED_RANKINGS_PATH)
    frame = frame.sort_values(["incident_id", "rank"], kind="stable")
    return frame


def build_candidate_lists(frame: pd.DataFrame) -> dict[str, list[tuple[str, float, int]]]:
    candidates: dict[str, list[tuple[str, float, int]]] = {}
    for incident_id, group in frame.groupby("incident_id", sort=False):
        top = group[group["rank"] <= 5].sort_values("rank")
        candidates[incident_id] = [
            (row.node_id, float(row.predicted_prob), int(row.rank))
            for row in top.itertuples(index=False)
        ]
    return candidates


def load_shap_evidence() -> dict[tuple[str, str], list[tuple[str, float]]]:
    frames = [pd.read_csv(path) for path in FOLD_SHAP_PATHS if path.exists()]
    if not frames:
        return {}
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.sort_values(
        ["incident_id", "node_id", "feature_rank"], kind="stable"
    )
    evidence: dict[tuple[str, str], list[tuple[str, float]]] = {}
    for (incident_id, node_id), group in frame.groupby(
        ["incident_id", "node_id"], sort=False
    ):
        evidence[(incident_id, node_id)] = [
            (row.feature, round(float(row.shap_value), 4))
            for row in group.itertuples(index=False)
        ]
    return evidence


def shap_for_incident(
    evidence: dict[tuple[str, str], list[tuple[str, float]]],
    incident_id: str,
    candidates: list[tuple[str, float, int]],
) -> dict[str, list[tuple[str, float]]]:
    result: dict[str, list[tuple[str, float]]] = {}
    for node_id, _, _ in candidates:
        values = evidence.get((incident_id, node_id))
        if values:
            result[node_id] = values
    return result


def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATASET_PATH)


def load_existing_results() -> dict[str, pd.DataFrame]:
    return {
        "Exp4": pd.read_csv(EXP4_PATH),
        "Exp5": pd.read_csv(EXP5_PATH),
    }


def prepare_incidents(
    config: Config,
    dataset: pd.DataFrame,
) -> tuple[list[Any], ComponentCanonicalizer, TelemetryLoader, EvidenceGraphBuilder]:
    canonicalizer = ComponentCanonicalizer(config.paths.dataset_root)
    extractor = IncidentExtractor(
        dataset_root=config.paths.dataset_root,
        pre_window_minutes=config.preprocessing.pre_window_minutes,
        cloudbeds=config.preprocessing.cloudbeds,
        dates=config.preprocessing.incident_dates,
        canonicalizer=canonicalizer,
    )
    dataset_ids = set(dataset["incident_id"].unique().tolist())
    incidents = [
        incident
        for incident in extractor.extract()
        if incident.trace_available and incident.incident_id in dataset_ids
    ]
    incidents.sort(key=lambda item: item.incident_id)
    found = {incident.incident_id for incident in incidents}
    missing = sorted(dataset_ids - found)
    if missing:
        raise RuntimeError(f"Missing incidents for Step 2: {missing}")
    loader = TelemetryLoader(config.paths.dataset_root)
    graph_builder = EvidenceGraphBuilder(canonicalizer)
    return incidents, canonicalizer, loader, graph_builder


def load_project() -> tuple[Config, pd.DataFrame]:
    config = load_project_config()
    dataset = load_dataset()
    return config, dataset


def llm_client():
    from src.llm.inference import LLMClient

    return LLMClient(build_llm_config())


def write_json(path: str | Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def append_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=str) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    target = Path(path)
    if not target.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(target, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def existing_pairs(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> set[tuple]:
    return {tuple(row[key] for key in keys) for row in rows}


def task_type_value(incident: Any):
    if incident.task_types:
        return incident.task_types[0]
    from src.data.types import TaskType

    return TaskType.ALL_THREE
