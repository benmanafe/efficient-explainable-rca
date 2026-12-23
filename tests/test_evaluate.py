import numpy as np
import pytest

from src.ranking.evaluate import RankingEvaluator


class TestTopKAccuracy:
    def test_hit_in_top_3(self):
        preds = [("svc-a", 0.9), ("svc-b", 0.5), ("svc-c", 0.2)]
        gt = ["svc-b"]
        result = RankingEvaluator.compute_top_k_accuracy(preds, gt, 3)
        assert result == 1.0

    def test_miss_in_top_3(self):
        preds = [("svc-a", 0.9), ("svc-b", 0.5), ("svc-c", 0.2)]
        gt = ["svc-d"]
        result = RankingEvaluator.compute_top_k_accuracy(preds, gt, 3)
        assert result == 0.0

    def test_hit_in_top_1(self):
        preds = [("svc-a", 0.9), ("svc-b", 0.5)]
        gt = ["svc-a"]
        result = RankingEvaluator.compute_top_k_accuracy(preds, gt, 1)
        assert result == 1.0

    def test_miss_in_top_1(self):
        preds = [("svc-a", 0.9), ("svc-b", 0.5)]
        gt = ["svc-b"]
        result = RankingEvaluator.compute_top_k_accuracy(preds, gt, 1)
        assert result == 0.0

    def test_empty_predictions(self):
        result = RankingEvaluator.compute_top_k_accuracy([], ["svc-a"], 3)
        assert result == 0.0

    def test_empty_ground_truth(self):
        preds = [("svc-a", 0.9)]
        result = RankingEvaluator.compute_top_k_accuracy(preds, [], 3)
        assert result == 0.0

    def test_zero_k(self):
        preds = [("svc-a", 0.9)]
        gt = ["svc-a"]
        result = RankingEvaluator.compute_top_k_accuracy(preds, gt, 0)
        assert result == 0.0

    def test_multiple_ground_truth_one_hit(self):
        preds = [("svc-a", 0.9), ("svc-b", 0.5), ("svc-c", 0.2)]
        gt = ["svc-x", "svc-b", "svc-y"]
        result = RankingEvaluator.compute_top_k_accuracy(preds, gt, 2)
        assert result == 1.0


class TestMRR:
    def test_hit_at_rank_1(self):
        preds = [("svc-a", 0.9), ("svc-b", 0.5)]
        gt = ["svc-a"]
        result = RankingEvaluator.compute_mrr(preds, gt)
        assert result == 1.0

    def test_hit_at_rank_2(self):
        preds = [("svc-a", 0.9), ("svc-b", 0.5), ("svc-c", 0.2)]
        gt = ["svc-b"]
        result = RankingEvaluator.compute_mrr(preds, gt)
        assert result == 0.5

    def test_hit_at_rank_3(self):
        preds = [("svc-a", 0.9), ("svc-b", 0.5), ("svc-c", 0.2)]
        gt = ["svc-c"]
        result = RankingEvaluator.compute_mrr(preds, gt)
        assert result == pytest.approx(1.0 / 3.0)

    def test_multiple_ground_truths(self):
        preds = [("svc-a", 0.9), ("svc-b", 0.5), ("svc-c", 0.2)]
        gt = ["svc-c", "svc-a"]
        result = RankingEvaluator.compute_mrr(preds, gt)
        expected = (1.0 / 3.0 + 1.0 / 1.0) / 2.0
        assert result == pytest.approx(expected)

    def test_no_hit(self):
        preds = [("svc-a", 0.9), ("svc-b", 0.5)]
        gt = ["svc-z"]
        result = RankingEvaluator.compute_mrr(preds, gt)
        assert result == 0.0

    def test_empty_predictions(self):
        result = RankingEvaluator.compute_mrr([], ["svc-a"])
        assert result == 0.0

    def test_empty_ground_truth(self):
        preds = [("svc-a", 0.9)]
        result = RankingEvaluator.compute_mrr(preds, [])
        assert result == 0.0


class TestEvaluateIncidents:
    def test_single_incident_hit(self):
        preds = [[("svc-a", 0.9), ("svc-b", 0.5)]]
        gts = [["svc-a"]]
        result = RankingEvaluator.evaluate_incidents(preds, gts, ks=[1, 3])
        assert result["top_1_accuracy"] == 1.0
        assert result["top_3_accuracy"] == 1.0
        assert result["mrr"] == 1.0
        assert result["n_incidents"] == 1

    def test_multiple_incidents(self):
        preds = [
            [("svc-a", 0.9), ("svc-b", 0.5)],
            [("svc-a", 0.9), ("svc-b", 0.5)],
        ]
        gts = [["svc-a"], ["svc-c"]]
        result = RankingEvaluator.evaluate_incidents(preds, gts, ks=[1])
        assert result["top_1_accuracy"] == 0.5
        assert result["mrr"] == 0.5
        assert result["n_incidents"] == 2

    def test_defaults_to_1_3_5(self):
        preds = [[("svc-a", 0.9), ("svc-b", 0.5)]]
        gts = [["svc-b"]]
        result = RankingEvaluator.evaluate_incidents(preds, gts)
        assert "top_1_accuracy" in result
        assert "top_3_accuracy" in result
        assert "top_5_accuracy" in result

    def test_mismatched_length_raises(self):
        with pytest.raises(ValueError, match="must have same length"):
            RankingEvaluator.evaluate_incidents(
                [[("a", 0.5)]],
                [["a"], ["b"]],
            )
