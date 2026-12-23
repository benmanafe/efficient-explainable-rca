import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src.ranking.features import (
    CATEGORICAL_COLUMNS,
    META_COLUMNS,
    build_feature_pipeline,
    get_categorical_columns,
    get_feature_columns,
    get_feature_names,
    get_numeric_columns,
    split_features_labels,
)


@pytest.fixture
def sample_df() -> pd.DataFrame:
    np.random.seed(42)
    n = 50
    rows = []
    for i in range(n):
        rows.append({
            "incident_id": f"inc_{i % 5}",
            "cloudbed": "cloudbed-1" if i < 30 else "cloudbed-2",
            "node_id": f"node_{i}",
            "is_root_cause": 1 if i < 5 else 0,
            "root_cause_reason": "reason" if i < 5 else "",
            "span_count": float(np.random.randint(0, 100)),
            "avg_duration_us": float(np.random.uniform(0, 500)),
            "error_rate": float(np.random.uniform(0, 1)),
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


class TestFeatureColumns:
    def test_get_feature_columns_excludes_meta(self, sample_df: pd.DataFrame):
        cols = get_feature_columns(sample_df)
        for m in META_COLUMNS:
            assert m not in cols

    def test_get_numeric_columns(self, sample_df: pd.DataFrame):
        cols = get_numeric_columns(sample_df)
        assert "span_count" in cols
        assert "avg_duration_us" in cols
        for cat in CATEGORICAL_COLUMNS:
            assert cat not in cols

    def test_get_categorical_columns(self, sample_df: pd.DataFrame):
        cols = get_categorical_columns(sample_df)
        assert "level_service" in cols
        assert "span_count" not in cols

    def test_split_features_labels(self, sample_df: pd.DataFrame):
        X, y = split_features_labels(sample_df)
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.Series)
        assert "is_root_cause" not in X.columns
        assert "node_id" not in X.columns
        assert y.name == "is_root_cause"


class TestBuildFeaturePipeline:
    def test_pipeline_fits_and_transforms(self, sample_df: pd.DataFrame):
        numeric = get_numeric_columns(sample_df)
        categorical = get_categorical_columns(sample_df)
        pipeline = build_feature_pipeline(numeric, categorical)
        X, y = split_features_labels(sample_df)
        X_t = pipeline.fit_transform(X, y)
        assert isinstance(X_t, np.ndarray)

    def test_pipeline_output_shape(self, sample_df: pd.DataFrame):
        numeric = get_numeric_columns(sample_df)
        categorical = get_categorical_columns(sample_df)
        pipeline = build_feature_pipeline(numeric, categorical)
        X, y = split_features_labels(sample_df)
        X_t = pipeline.fit_transform(X, y)
        n_expected = len(numeric) + len(categorical)
        assert X_t.shape[1] == n_expected
        assert X_t.shape[0] == len(sample_df)

    def test_scaling_produces_zero_mean(self, sample_df: pd.DataFrame):
        numeric = get_numeric_columns(sample_df)
        pipeline = build_feature_pipeline(numeric, [])
        X, y = split_features_labels(sample_df)
        X_t = pipeline.fit_transform(X, y)
        means = np.mean(X_t, axis=0)
        for m in means:
            assert abs(m) < 1e-10

    def test_scaling_produces_unit_variance(self, sample_df: pd.DataFrame):
        numeric = get_numeric_columns(sample_df)
        pipeline = build_feature_pipeline(numeric, [])
        X, y = split_features_labels(sample_df)
        X_t = pipeline.fit_transform(X, y)
        stds = np.std(X_t, axis=0, ddof=0)
        for s in stds:
            assert abs(s - 1.0) < 1e-10

    def test_empty_categorical_works(self, sample_df: pd.DataFrame):
        numeric = get_numeric_columns(sample_df)
        pipeline = build_feature_pipeline(numeric, [])
        X, y = split_features_labels(sample_df)
        X_t = pipeline.fit_transform(X, y)
        assert X_t.shape[1] == len(numeric)

    def test_empty_numeric_fallback(self):
        pipeline = build_feature_pipeline([], [])
        assert isinstance(pipeline, Pipeline)

    def test_dense_output(self, sample_df: pd.DataFrame):
        numeric = get_numeric_columns(sample_df)
        pipeline = build_feature_pipeline(numeric, [])
        X, y = split_features_labels(sample_df)
        X_t = pipeline.fit_transform(X, y)
        assert not hasattr(X_t, "toarray")


class TestGetFeatureNames:
    def test_length_matches_transform(self, sample_df: pd.DataFrame):
        numeric = get_numeric_columns(sample_df)
        categorical = get_categorical_columns(sample_df)
        pipeline = build_feature_pipeline(numeric, categorical)
        X, y = split_features_labels(sample_df)
        X_t = pipeline.fit_transform(X, y)
        names = get_feature_names(pipeline, numeric, categorical)
        assert len(names) == X_t.shape[1]

    def test_numeric_names_preserved(self, sample_df: pd.DataFrame):
        numeric = get_numeric_columns(sample_df)
        pipeline = build_feature_pipeline(numeric, [])
        X, y = split_features_labels(sample_df)
        X_t = pipeline.fit_transform(X, y)
        names = get_feature_names(pipeline, numeric, [])
        for name in numeric:
            assert name in names
