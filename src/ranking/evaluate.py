from __future__ import annotations

from typing import Any

import numpy as np


class RankingEvaluator:
    @staticmethod
    def compute_top_k_accuracy(
        predictions: list[tuple[str, float]],
        ground_truth: list[str],
        k: int,
    ) -> float:
        if not predictions or not ground_truth or k <= 0:
            return 0.0

        top_k_nodes = {node_id for node_id, _ in predictions[:k]}
        hits = sum(1 for gt in ground_truth if gt in top_k_nodes)
        return 1.0 if hits > 0 else 0.0

    @staticmethod
    def compute_mrr(
        predictions: list[tuple[str, float]],
        ground_truth: list[str],
    ) -> float:
        if not predictions or not ground_truth:
            return 0.0

        reciprocal_ranks: list[float] = []
        for gt in ground_truth:
            for rank, (node_id, _) in enumerate(predictions, start=1):
                if node_id == gt:
                    reciprocal_ranks.append(1.0 / rank)
                    break
            else:
                reciprocal_ranks.append(0.0)

        return float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0

    @staticmethod
    def evaluate_incidents(
        all_predictions: list[list[tuple[str, float]]],
        all_ground_truths: list[list[str]],
        ks: list[int] | None = None,
    ) -> dict[str, Any]:
        if ks is None:
            ks = [1, 3, 5]
        if len(all_predictions) != len(all_ground_truths):
            raise ValueError(
                f"Predictions ({len(all_predictions)}) and ground truths "
                f"({len(all_ground_truths)}) must have same length"
            )

        results: dict[str, Any] = {}
        for k in ks:
            accs = [
                RankingEvaluator.compute_top_k_accuracy(pred, gt, k)
                for pred, gt in zip(all_predictions, all_ground_truths)
            ]
            results[f"top_{k}_accuracy"] = round(float(np.mean(accs)), 4)

        mrrs = [
            RankingEvaluator.compute_mrr(pred, gt)
            for pred, gt in zip(all_predictions, all_ground_truths)
        ]
        results["mrr"] = round(float(np.mean(mrrs)), 4)
        results["n_incidents"] = len(all_predictions)

        return results
