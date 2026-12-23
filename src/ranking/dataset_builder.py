from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.canonicalizer import ComponentCanonicalizer
from src.data.incident_extractor import IncidentExtractor
from src.data.loader import TelemetryLoader
from src.data.types import Incident
from src.graph.builder import EvidenceGraphBuilder
from src.graph.feature_extractor import FeatureExtractor
from src.utils.io_utils import ensure_dir


class TrainingDatasetBuilder:
    def __init__(
        self,
        incident_extractor: IncidentExtractor,
        loader: TelemetryLoader,
        graph_builder: EvidenceGraphBuilder,
        feature_extractor: FeatureExtractor,
    ):
        self._incident_extractor = incident_extractor
        self._loader = loader
        self._graph_builder = graph_builder
        self._feature_extractor = feature_extractor

    def build(self, output_path: str | Path | None = None) -> pd.DataFrame:
        incidents = self._incident_extractor.extract()
        all_rows: list[dict[str, Any]] = []
        all_feature_names: set[str] = set()

        incident_rows: dict[str, list[dict[str, Any]]] = {}

        for inc in incidents:
            if not inc.trace_available:
                continue

            telemetry = self._loader.get_telemetry_window(inc)
            graph = self._graph_builder.build(inc, telemetry)
            matrix, node_ids, feature_names = (
                self._feature_extractor.extract_node_features(graph)
            )

            feature_names_set = set(feature_names)
            all_feature_names.update(feature_names_set)

            rows_for_incident: list[dict[str, Any]] = []
            for i, node_id in enumerate(node_ids):
                row: dict[str, Any] = {
                    "incident_id": inc.incident_id,
                    "cloudbed": inc.cloudbed,
                    "node_id": node_id,
                    "is_root_cause": int(graph.nodes[node_id].is_root_cause),
                    "root_cause_reason": (
                        graph.nodes[node_id].root_cause_reason or ""
                    ),
                }
                for j, fname in enumerate(feature_names):
                    row[fname] = float(matrix[i, j])
                rows_for_incident.append(row)

            incident_rows[inc.incident_id] = rows_for_incident
            all_rows.extend(rows_for_incident)

        if not all_rows:
            return pd.DataFrame()

        df = pd.DataFrame(all_rows)
        feature_cols = list(
            f for f in df.columns
            if f not in {"incident_id", "cloudbed", "node_id",
                          "is_root_cause", "root_cause_reason"}
        )

        for col in feature_cols:
            df[col] = df[col].fillna(0.0).astype(np.float64)

        if output_path is not None:
            output = Path(output_path)
            ensure_dir(output.parent)
            df.to_csv(output, index=False)

        return df

    @staticmethod
    def get_statistics(df: pd.DataFrame) -> dict[str, Any]:
        if df.empty:
            return {
                "total_nodes": 0,
                "total_incidents": 0,
                "positive_ratio": 0.0,
                "n_features": 0,
                "memory_mb": 0.0,
            }

        meta_cols = {"incident_id", "cloudbed", "node_id",
                     "is_root_cause", "root_cause_reason"}
        feature_cols = [c for c in df.columns if c not in meta_cols]
        n_features = len(feature_cols)
        n_incidents = df["incident_id"].nunique()
        n_nodes = len(df)
        pos_ratio = float(df["is_root_cause"].mean())
        mem_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)

        return {
            "total_nodes": n_nodes,
            "total_incidents": n_incidents,
            "positive_ratio": round(pos_ratio, 4),
            "n_features": n_features,
            "memory_mb": round(mem_mb, 2),
        }
