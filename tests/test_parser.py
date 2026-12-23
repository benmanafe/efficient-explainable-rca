import csv
from pathlib import Path

import pytest

from src.data.parser import QueryParser, RecordParser
from src.data.types import IncidentLabel


FIXTURES = Path(__file__).parent / "fixtures"
DATASET_ROOT = str(FIXTURES)
QUERY_FIXTURE = FIXTURES / "cloudbed-1" / "query.csv"
RECORD_FIXTURE = FIXTURES / "cloudbed-1" / "record.csv"


class TestQueryParser:
    def test_parse_returns_all_rows(self):
        parser = QueryParser()
        rows = parser._parse_file(QUERY_FIXTURE)
        assert len(rows) == 4

    def test_parse_has_expected_keys(self):
        parser = QueryParser()
        rows = parser._parse_file(QUERY_FIXTURE)
        for row in rows:
            assert "task_index" in row
            assert "instruction" in row
            assert "scoring_points" in row

    def test_enrich_sets_cloudbed(self):
        parser = QueryParser()
        rows = parser._parse_file(QUERY_FIXTURE)
        enriched = parser.enrich(rows, "cloudbed-1")
        for row in enriched:
            assert row["cloudbed"] == "cloudbed-1"

    def test_enrich_parses_time_window(self):
        parser = QueryParser()
        rows = parser._parse_file(QUERY_FIXTURE)
        enriched = parser.enrich(rows, "cloudbed-1")
        first = enriched[0]
        assert first["date"] == "2022-03-20"
        assert first["window_start"] is not None
        assert first["window_end"] is not None
        assert first["window_end"] > first["window_start"]

    def test_failure_count_single(self):
        parser = QueryParser()
        rows = parser._parse_file(QUERY_FIXTURE)
        enriched = parser.enrich(rows, "cloudbed-1")
        first = enriched[0]
        assert first["failure_count"] == 1

    def test_failure_count_double(self):
        parser = QueryParser()
        rows = parser._parse_file(QUERY_FIXTURE)
        enriched = parser.enrich(rows, "cloudbed-1")
        fourth = enriched[3]
        assert fourth["failure_count"] == 2

    def test_multi_line_scoring_points(self):
        parser = QueryParser()
        rows = parser._parse_file(QUERY_FIXTURE)
        first = rows[0]
        sp = first["scoring_points"]
        assert "shippingservice-1" in sp
        assert "container read I/O load" in sp

    def test_parse_all_returns_cloudbed(self):
        result = QueryParser.parse_all(DATASET_ROOT, ["cloudbed-1"])
        assert "cloudbed-1" in result
        assert len(result["cloudbed-1"]) > 0


class TestRecordParser:
    def test_parse_returns_labels(self):
        parser = RecordParser()
        labels = parser.parse("cloudbed-1", DATASET_ROOT)
        assert len(labels) > 0
        assert all(isinstance(l, IncidentLabel) for l in labels)

    def test_parse_correct_fields(self):
        parser = RecordParser()
        labels = parser.parse("cloudbed-1", DATASET_ROOT)
        first = labels[0]
        assert first.component == "shippingservice-1"
        assert first.reason == "container read I/O load"
        assert first.timestamp == 1647738546
        assert first.level == "pod"

    def test_parse_all_multiple_cloudbeds(self):
        result = RecordParser.parse_all(DATASET_ROOT, ["cloudbed-1"])
        assert "cloudbed-1" in result
        assert len(result["cloudbed-1"]) == 4
