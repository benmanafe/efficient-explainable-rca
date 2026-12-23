from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.graph.evidence_graph import EvidenceGraph
from src.graph.feature_extractor import FeatureExtractor


class EvidenceRanker:
    def __init__(
        self,
        model_path: str | Path,
        scaler_path: str | Path,
        shap_path: str | Path | None = None,
    ):
        model_path = Path(model_path)
        scaler_path = Path(scaler_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not scaler_path.exists():
            raise FileNotFoundError(f"Scaler file not found: {scaler_path}")
        self._model = joblib.load(str(model_path))
        self._pipeline: Pipeline = joblib.load(str(scaler_path))
        self._feature_extractor = FeatureExtractor()
        self._shap_explainer = None
        if shap_path:
            sp = Path(shap_path)
            if sp.exists():
                self._shap_explainer = joblib.load(str(sp))

    def _transform_graph(self, graph: EvidenceGraph) -> tuple[np.ndarray, list[str], list[str]]:
        matrix, node_ids, feature_names = (
            self._feature_extractor.extract_node_features(graph)
        )
        if len(node_ids) == 0:
            return np.empty((0, 0)), [], []
        graph_df = pd.DataFrame(matrix, columns=feature_names)
        aligned = self._align_features(graph_df)
        X_t = self._pipeline.transform(aligned)
        return X_t, node_ids, feature_names

    def rank(self, graph: EvidenceGraph) -> list[tuple[str, float]]:
        X_t, node_ids, _ = self._transform_graph(graph)
        if len(node_ids) == 0:
            return []
        probs = self._model.predict_proba(X_t)[:, 1]
        ranked = sorted(
            zip(node_ids, probs.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )
        return ranked

    def top_k(
        self, graph: EvidenceGraph, k: int
    ) -> list[tuple[str, float]]:
        ranked = self.rank(graph)
        return ranked[:k]

    def explain_predictions(
        self, graph: EvidenceGraph, top_k: int = 5,
    ) -> dict[str, Any]:
        """Return per-node SHAP values for the top-k ranked suspects.

        Returns:
            {
                "ranked": [(node_id, prob), ...],
                "shap_values": {node_id: [(feature_name, shap_value), ...], ...},
                "feature_names": [name, ...],
            }
        """
        X_t, node_ids, feature_names = self._transform_graph(graph)
        if len(node_ids) == 0:
            return {"ranked": [], "shap_values": {}, "feature_names": []}

        probs = self._model.predict_proba(X_t)[:, 1]
        ranked = sorted(
            zip(node_ids, probs.tolist()),
            key=lambda x: x[1],
            reverse=True,
        )

        result = {
            "ranked": ranked,
            "shap_values": {},
            "feature_names": feature_names,
        }

        if self._shap_explainer is None:
            return result

        top_ids = [nid for nid, _ in ranked[:top_k]]
        top_indices = [node_ids.index(nid) for nid in top_ids]

        try:
            raw = self._shap_explainer.shap_values(X_t[top_indices])
            if isinstance(raw, list):
                shap_vals = np.array(raw[1])
            elif raw.ndim == 3:
                shap_vals = raw[:, :, 1]
            else:
                shap_vals = raw
            if shap_vals.ndim == 1:
                shap_vals = shap_vals.reshape(1, -1)
        except Exception:
            return result

        for i, nid in enumerate(top_ids):
            contributions = sorted(
                zip(feature_names, shap_vals[i].tolist()),
                key=lambda x: abs(x[1]) if not isinstance(x[1], (list, np.ndarray)) else 0,
                reverse=True,
            )
            result["shap_values"][nid] = [
                (name, round(val, 4)) for name, val in contributions
            ]

        return result

    @staticmethod
    def _get_pipeline_columns(pipeline: Pipeline) -> list[str]:
        ct = pipeline.named_steps.get("preprocessor")
        if ct is None:
            return []
        cols: list[str] = []
        for name, _, column_list in ct.transformers_:
            if isinstance(column_list, (list, tuple)):
                cols.extend(column_list)
        return cols

    def _align_features(self, graph_df: pd.DataFrame) -> pd.DataFrame:
        expected = self._get_pipeline_columns(self._pipeline)
        if not expected:
            return graph_df
        data: dict[str, np.ndarray] = {}
        for col in expected:
            if col in graph_df.columns:
                data[col] = graph_df[col].astype(np.float64).values
            else:
                data[col] = np.zeros(len(graph_df), dtype=np.float64)
        return pd.DataFrame(data, index=graph_df.index)
