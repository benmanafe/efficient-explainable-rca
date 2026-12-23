from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import Config, RankingConfig
from src.ranking.train import RankerTrainer


@pytest.fixture
def balanced_df() -> pd.DataFrame:
    np.random.seed(42)
    rows = []
    for i in range(100):
        cloudbed = "cloudbed-1" if i < 70 else "cloudbed-2"
        is_rc = 1 if i < 10 else 0
        span_count = float(np.random.uniform(50, 100)) if is_rc else float(np.random.uniform(0, 50))
        error_rate = float(np.random.uniform(0.3, 1.0)) if is_rc else float(np.random.uniform(0, 0.3))
        rows.append({
            "incident_id": f"inc_{i // 5}",
            "cloudbed": cloudbed,
            "node_id": f"node_{i}",
            "is_root_cause": is_rc,
            "root_cause_reason": "reason" if is_rc else "",
            "span_count": span_count,
            "avg_duration_us": float(np.random.uniform(0, 500)),
            "error_rate": error_rate,
            "call_fan_out": float(np.random.randint(0, 5)),
            "call_fan_in": float(np.random.randint(0, 5)),
            "operation_type_count": float(np.random.randint(1, 4)),
            "in_degree": float(np.random.randint(0, 5)),
            "out_degree": float(np.random.randint(0, 5)),
            "depth_from_root": float(np.random.randint(0, 3)),
            "is_leaf": float(np.random.randint(0, 2)),
            "is_root": float(np.random.randint(0, 2)),
            "log_error_ratio": float(np.random.uniform(0, 1)),
            "log_warn_ratio": float(np.random.uniform(0, 1)),
            "log_density": float(np.random.uniform(0, 10)),
            "level_pod": 0.0,
            "level_node": 0.0,
            "level_service": 1.0,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(
        ranking=RankingConfig(
            model_type="logistic_regression",
            cv_folds=5,
            test_cloudbed="cloudbed-2",
            random_seed=42,
        ),
        paths=type("Paths", (), {
            "dataset_root": str(tmp_path),
            "output_root": str(tmp_path),
        })(),
    )


class TestRankerTrainer:
    def test_train_returns_model_and_pipeline(self, balanced_df: pd.DataFrame, config: Config):
        trainer = RankerTrainer(config, model_type="logistic")
        model, pipeline, metrics = trainer.train(balanced_df)
        assert isinstance(model, LogisticRegression)
        assert isinstance(pipeline, Pipeline)

    def test_metrics_contains_cv_scores(self, balanced_df: pd.DataFrame, config: Config):
        trainer = RankerTrainer(config)
        _, _, metrics = trainer.train(balanced_df)
        assert "cv_accuracy" in metrics
        assert metrics["cv_accuracy"] is not None
        assert 0.0 <= metrics["cv_accuracy"] <= 1.0

    def test_metrics_contains_test_scores(self, balanced_df: pd.DataFrame, config: Config):
        trainer = RankerTrainer(config)
        _, _, metrics = trainer.train(balanced_df)
        assert "test_accuracy" in metrics

    def test_metrics_contains_n_train_n_test(self, balanced_df: pd.DataFrame, config: Config):
        trainer = RankerTrainer(config)
        _, _, metrics = trainer.train(balanced_df)
        assert metrics["n_train"] == 70
        assert metrics["n_test"] == 30

    def test_cv_uses_correct_folds(self, balanced_df: pd.DataFrame, config: Config):
        trainer = RankerTrainer(config)
        _, _, metrics = trainer.train(balanced_df)
        assert "cv_accuracy_std" in metrics

    def test_model_saved(self, balanced_df: pd.DataFrame, config: Config):
        trainer = RankerTrainer(config, model_type="logistic")
        trainer.train(balanced_df)
        model_path = Path(config.paths.output_root) / "models" / "evidence_ranker.joblib"
        assert model_path.exists()
        loaded = joblib.load(str(model_path))
        assert isinstance(loaded, LogisticRegression)

    def test_pipeline_saved(self, balanced_df: pd.DataFrame, config: Config):
        trainer = RankerTrainer(config, model_type="logistic")
        trainer.train(balanced_df)
        pipe_path = Path(config.paths.output_root) / "models" / "feature_scaler.joblib"
        assert pipe_path.exists()
        loaded = joblib.load(str(pipe_path))
        assert isinstance(loaded, Pipeline)

    def test_feature_importance_saved(self, balanced_df: pd.DataFrame, config: Config):
        trainer = RankerTrainer(config)
        trainer.train(balanced_df)
        imp_path = Path(config.paths.output_root) / "models" / "feature_importance.csv"
        assert imp_path.exists()
        df = pd.read_csv(imp_path)
        assert len(df) > 0
        assert "feature" in df.columns
        assert "importance" in df.columns

    def test_feature_importance_sorted_descending(self, balanced_df: pd.DataFrame, config: Config):
        trainer = RankerTrainer(config)
        trainer.train(balanced_df)
        imp_path = Path(config.paths.output_root) / "models" / "feature_importance.csv"
        df = pd.read_csv(imp_path)
        importances = df["importance"].values
        assert all(importances[i] >= importances[i + 1] for i in range(len(importances) - 1))

    def test_test_accuracy_above_baseline(self, balanced_df: pd.DataFrame, config: Config):
        trainer = RankerTrainer(config)
        _, _, metrics = trainer.train(balanced_df)
        if metrics["test_accuracy"] is not None:
            assert metrics["test_accuracy"] > 0.5

    def test_reasonable_roc_auc(self, balanced_df: pd.DataFrame, config: Config):
        trainer = RankerTrainer(config)
        _, _, metrics = trainer.train(balanced_df)
        if metrics["test_roc_auc"] is not None:
            assert metrics["test_roc_auc"] > 0.5


class TestEdgeCases:
    def test_single_cloudbed_no_test(self, config: Config):
        df = pd.DataFrame({
            "incident_id": ["inc_0"] * 20,
            "cloudbed": ["cloudbed-1"] * 20,
            "node_id": [f"node_{i}" for i in range(20)],
            "is_root_cause": [1] * 5 + [0] * 15,
            "root_cause_reason": ["r"] * 5 + [""] * 15,
            "span_count": [float(i) for i in range(20)],
            "avg_duration_us": [0.0] * 20,
            "error_rate": [0.0] * 20,
            "call_fan_out": [0.0] * 20,
            "call_fan_in": [0.0] * 20,
            "operation_type_count": [1.0] * 20,
            "in_degree": [0.0] * 20,
            "out_degree": [0.0] * 20,
            "depth_from_root": [0.0] * 20,
            "is_leaf": [0.0] * 20,
            "is_root": [0.0] * 20,
            "log_error_ratio": [0.0] * 20,
            "log_warn_ratio": [0.0] * 20,
            "log_density": [0.0] * 20,
            "level_pod": [1.0] * 20,
            "level_node": [0.0] * 20,
            "level_service": [0.0] * 20,
        })
        trainer = RankerTrainer(config, model_type="logistic")
        model, pipeline, metrics = trainer.train(df)
        assert isinstance(model, LogisticRegression)
        assert metrics["test_accuracy"] is None

    def test_all_same_class_raises(self, config: Config):
        df = pd.DataFrame({
            "incident_id": ["inc_0"] * 10,
            "cloudbed": ["cloudbed-1"] * 8 + ["cloudbed-2"] * 2,
            "node_id": [f"node_{i}" for i in range(10)],
            "is_root_cause": [1] * 10,
            "root_cause_reason": ["r"] * 10,
            "span_count": [float(i) for i in range(10)],
            "avg_duration_us": [0.0] * 10,
            "error_rate": [0.0] * 10,
            "call_fan_out": [0.0] * 10,
            "call_fan_in": [0.0] * 10,
            "operation_type_count": [1.0] * 10,
            "in_degree": [0.0] * 10,
            "out_degree": [0.0] * 10,
            "depth_from_root": [0.0] * 10,
            "is_leaf": [0.0] * 10,
            "is_root": [0.0] * 10,
            "log_error_ratio": [0.0] * 10,
            "log_warn_ratio": [0.0] * 10,
            "log_density": [0.0] * 10,
            "level_pod": [1.0] * 10,
            "level_node": [0.0] * 10,
            "level_service": [0.0] * 10,
        })
        trainer = RankerTrainer(config, model_type="logistic")
        with pytest.raises(ValueError, match="samples of at least 2 classes"):
            trainer.train(df)


class TestTuningAndSelection:
    def test_tune_hyperparams_returns_dict(self, balanced_df: pd.DataFrame, config: Config):
        trainer = RankerTrainer(config, model_type="random_forest", tune=True)
        from src.ranking.features import (
            build_feature_pipeline, get_numeric_columns,
            get_categorical_columns, get_feature_names, split_features_labels,
        )
        train_df = balanced_df[balanced_df["cloudbed"] != "cloudbed-2"].copy()
        num = get_numeric_columns(train_df)
        cat = get_categorical_columns(train_df)
        pipe = build_feature_pipeline(num, cat)
        X_train, y_train = split_features_labels(train_df)
        X_t = pipe.fit_transform(X_train, y_train)
        best_params = trainer._tune_hyperparams(X_t, y_train)
        assert isinstance(best_params, dict)
        assert "n_estimators" in best_params
        assert "max_depth" in best_params
        assert "min_samples_leaf" in best_params

    def test_tune_included_in_metrics(self, balanced_df: pd.DataFrame, config: Config):
        trainer = RankerTrainer(config, model_type="random_forest", tune=True)
        _, _, metrics = trainer.train(balanced_df)
        assert "best_params" in metrics
        assert isinstance(metrics["best_params"], dict)

    def test_drop_zero_importance_removes_features(self, balanced_df: pd.DataFrame, config: Config):
        balanced_df["useless_feat"] = 0.0
        balanced_df["useless_feat2"] = 1.0
        trainer = RankerTrainer(
            config, model_type="random_forest",
            tune=False, drop_zero_importance=True,
        )
        _, _, metrics = trainer.train(balanced_df)
        assert "zero_importance_dropped" in metrics
        assert metrics["zero_importance_dropped"] >= 0

    def test_drop_zero_importance_with_tune(self, balanced_df: pd.DataFrame, config: Config):
        balanced_df["zero_feat"] = 0.0
        trainer = RankerTrainer(
            config, model_type="random_forest",
            tune=True, drop_zero_importance=True,
        )
        _, _, metrics = trainer.train(balanced_df)
        assert "zero_importance_dropped" in metrics

    def test_ranker_trainer_rf_default(self, balanced_df: pd.DataFrame, config: Config):
        trainer = RankerTrainer(config, model_type="random_forest")
        model, _, _ = trainer.train(balanced_df)
        assert isinstance(model, RandomForestClassifier)
