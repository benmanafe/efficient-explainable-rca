from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.canonicalizer import ComponentCanonicalizer
from src.data.incident_extractor import IncidentExtractor
from src.data.loader import TelemetryLoader
from src.graph.builder import EvidenceGraphBuilder
from src.graph.feature_extractor import FeatureExtractor
from src.ranking.dataset_builder import TrainingDatasetBuilder

FIXTURES = Path(__file__).parent / "fixtures"
DATASET_ROOT = str(FIXTURES)


@pytest.fixture
def builder() -> TrainingDatasetBuilder:
    canonicalizer = ComponentCanonicalizer()
    return TrainingDatasetBuilder(
        incident_extractor=IncidentExtractor(
            cloudbeds=["cloudbed-1"],
            dates=["2022-03-20"],
            dataset_root=DATASET_ROOT,
            canonicalizer=canonicalizer,
        ),
        loader=TelemetryLoader(DATASET_ROOT),
        graph_builder=EvidenceGraphBuilder(canonicalizer),
        feature_extractor=FeatureExtractor(),
    )


class TestTrainingDatasetBuilder:
    def test_returns_dataframe(self, builder: TrainingDatasetBuilder):
        df = builder.build()
        assert isinstance(df, pd.DataFrame)

    def test_has_expected_metadata_columns(self, builder: TrainingDatasetBuilder):
        df = builder.build()
        expected = {"incident_id", "cloudbed", "node_id",
                     "is_root_cause", "root_cause_reason"}
        assert expected.issubset(set(df.columns))

    def test_has_feature_columns(self, builder: TrainingDatasetBuilder):
        df = builder.build()
        feature_cols = [
            "span_count", "avg_duration_us", "error_rate",
            "call_fan_out", "call_fan_in", "operation_type_count",
            "log_error_ratio", "log_warn_ratio", "log_density",
            "in_degree", "out_degree", "depth_from_root",
            "is_leaf", "is_root",
            "level_pod", "level_node", "level_service",
        ]
        for col in feature_cols:
            assert col in df.columns, f"Missing column: {col}"

    def test_total_row_count(self, builder: TrainingDatasetBuilder):
        df = builder.build()
        assert len(df) >= 6

    def test_is_root_cause_is_int_binary(self, builder: TrainingDatasetBuilder):
        df = builder.build()
        assert df["is_root_cause"].dropna().apply(
            lambda x: x in (0, 1, 0.0, 1.0)
        ).all()

    def test_root_cause_reason_populated_for_positive(self, builder: TrainingDatasetBuilder):
        df = builder.build()
        positives = df[df["is_root_cause"] == 1]
        if len(positives) > 0:
            assert (positives["root_cause_reason"] != "").all()

    def test_root_cause_reason_empty_for_negative(self, builder: TrainingDatasetBuilder):
        df = builder.build()
        negatives = df[df["is_root_cause"] == 0]
        assert (negatives["root_cause_reason"] == "").all()

    def test_no_nan_in_feature_columns(self, builder: TrainingDatasetBuilder):
        df = builder.build()
        meta = {"incident_id", "cloudbed", "node_id",
                "is_root_cause", "root_cause_reason"}
        feature_cols = [c for c in df.columns if c not in meta]
        assert not df[feature_cols].isnull().any().any()

    def test_feature_columns_are_numeric(self, builder: TrainingDatasetBuilder):
        df = builder.build()
        meta = {"incident_id", "cloudbed", "node_id",
                "is_root_cause", "root_cause_reason"}
        feature_cols = [c for c in df.columns if c not in meta]
        for col in feature_cols:
            assert np.issubdtype(df[col].dtype, np.floating), \
                f"Column {col} has dtype {df[col].dtype}"

    def test_incident_id_column_populated(self, builder: TrainingDatasetBuilder):
        df = builder.build()
        assert df["incident_id"].notna().all()
        assert "cloudbed-1_2022-03-20" in df["incident_id"].values[0]

    def test_cloudbed_column(self, builder: TrainingDatasetBuilder):
        df = builder.build()
        assert (df["cloudbed"] == "cloudbed-1").all()

    def test_can_save_to_csv(self, builder: TrainingDatasetBuilder, tmp_path: Path):
        output = tmp_path / "training_dataset.csv"
        df = builder.build(output_path=output)
        assert output.exists()
        loaded = pd.read_csv(output)
        assert len(loaded) == len(df)
        assert list(loaded.columns) == list(df.columns)


class TestTrainingDatasetBuilderStatistics:
    def test_statistics_returned(self, builder: TrainingDatasetBuilder):
        df = builder.build()
        stats = TrainingDatasetBuilder.get_statistics(df)
        assert stats["total_nodes"] > 0
        assert stats["total_incidents"] > 0
        assert stats["n_features"] >= 17
        assert stats["memory_mb"] > 0.0

    def test_positive_ratio_in_range(self, builder: TrainingDatasetBuilder):
        df = builder.build()
        stats = TrainingDatasetBuilder.get_statistics(df)
        assert 0.0 <= stats["positive_ratio"] <= 1.0

    def test_statistics_empty_dataframe(self):
        df = pd.DataFrame()
        stats = TrainingDatasetBuilder.get_statistics(df)
        assert stats["total_nodes"] == 0
        assert stats["total_incidents"] == 0
        assert stats["positive_ratio"] == 0.0


class TestTrainingDatasetBuilderMultipleCloudbeds:
    def test_both_cloudbeds(self):
        canonicalizer = ComponentCanonicalizer()
        builder = TrainingDatasetBuilder(
            incident_extractor=IncidentExtractor(
                cloudbeds=["cloudbed-1", "cloudbed-2"],
                dates=["2022-03-20", "2022-03-21"],
                dataset_root=DATASET_ROOT,
            ),
            loader=TelemetryLoader(DATASET_ROOT),
            graph_builder=EvidenceGraphBuilder(canonicalizer),
            feature_extractor=FeatureExtractor(),
        )
        df = builder.build()
        assert "cloudbed-1" in df["cloudbed"].values
        assert "cloudbed-2" not in df["cloudbed"].values

    def test_cloudbed_2_no_trace_data(self):
        canonicalizer = ComponentCanonicalizer()
        builder = TrainingDatasetBuilder(
            incident_extractor=IncidentExtractor(
                cloudbeds=["cloudbed-2"],
                dates=["2022-03-21"],
                dataset_root=DATASET_ROOT,
            ),
            loader=TelemetryLoader(DATASET_ROOT),
            graph_builder=EvidenceGraphBuilder(canonicalizer),
            feature_extractor=FeatureExtractor(),
        )
        df = builder.build()
        assert len(df) == 0
