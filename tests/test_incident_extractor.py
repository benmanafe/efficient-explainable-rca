from pathlib import Path

from src.data.incident_extractor import IncidentExtractor
from src.data.types import TaskType
from src.utils.time_utils import time_str_to_epoch, epoch_to_datetime

FIXTURES = Path(__file__).parent / "fixtures"
DATASET_ROOT = str(FIXTURES)


def _make_extractor(
    cloudbeds: list[str] | None = None,
    dates: list[str] | None = None,
    pre_window: int = 30,
) -> IncidentExtractor:
    return IncidentExtractor(
        pre_window_minutes=pre_window,
        cloudbeds=cloudbeds,
        dates=dates,
        dataset_root=DATASET_ROOT,
    )


class TestDeduplication:
    def test_deduplicates_duplicate_queries(self):
        extractor = _make_extractor(cloudbeds=["cloudbed-1"], dates=["2022-03-20"])
        incidents = extractor.extract()
        assert len(incidents) == 3
        ids = [i.incident_id for i in incidents]
        assert len(ids) == len(set(ids))
        ids = [i.incident_id for i in incidents]
        assert len(ids) == len(set(ids))

    def test_double_failure_incident(self):
        extractor = _make_extractor(cloudbeds=["cloudbed-1"], dates=["2022-03-20"])
        incidents = extractor.extract()
        double = [i for i in incidents if i.failure_count == 2]
        assert len(double) >= 1


class TestIncidentProperties:
    def test_incident_has_correct_cloudbed(self):
        extractor = _make_extractor(cloudbeds=["cloudbed-1"])
        incidents = extractor.extract()
        for inc in incidents:
            assert inc.cloudbed == "cloudbed-1"

    def test_incident_has_correct_date(self):
        extractor = _make_extractor(cloudbeds=["cloudbed-1"], dates=["2022-03-20"])
        incidents = extractor.extract()
        for inc in incidents:
            assert inc.date == "2022-03-20"

    def test_incident_has_telemetry_window(self):
        extractor = _make_extractor(cloudbeds=["cloudbed-1"], dates=["2022-03-20"])
        incidents = extractor.extract()
        for inc in incidents:
            assert inc.telemetry_start < inc.telemetry_end
            assert inc.telemetry_start < inc.window_start

    def test_telemetry_start_is_pre_window(self):
        extractor = _make_extractor(cloudbeds=["cloudbed-1"], dates=["2022-03-20"],
                                    pre_window=30)
        incidents = extractor.extract()
        for inc in incidents:
            expected = inc.window_start - 1800
            assert inc.telemetry_start == expected

    def test_incident_id_format(self):
        extractor = _make_extractor(cloudbeds=["cloudbed-1"], dates=["2022-03-20"])
        incidents = extractor.extract()
        for inc in incidents:
            assert inc.incident_id.startswith("cloudbed-1")
            assert "2022-03-20" in inc.incident_id
            assert inc.incident_id.count("_") >= 2


class TestTaskTypes:
    def test_task_types_are_collected_from_queries(self):
        extractor = _make_extractor(cloudbeds=["cloudbed-1"], dates=["2022-03-20"])
        incidents = extractor.extract()
        task_6_incidents = [i for i in incidents if TaskType.COMPONENT_REASON in i.task_types]
        assert len(task_6_incidents) >= 1

    def test_duplicate_task_types_not_repeated(self):
        extractor = _make_extractor(cloudbeds=["cloudbed-1"], dates=["2022-03-20"])
        incidents = extractor.extract()
        for inc in incidents:
            assert len(inc.task_types) == len(set(inc.task_types))


class TestLabels:
    def test_labels_attached_for_matching_windows(self):
        extractor = _make_extractor(cloudbeds=["cloudbed-1"], dates=["2022-03-20"])
        incidents = extractor.extract()
        all_labels = sum(len(i.labels) for i in incidents)
        assert all_labels > 0

    def test_label_fields_are_correct(self):
        extractor = _make_extractor(cloudbeds=["cloudbed-1"], dates=["2022-03-20"])
        incidents = extractor.extract()
        for inc in incidents:
            for label in inc.labels:
                assert label.component
                assert label.reason
                assert label.timestamp > 0
                assert label.level in ("pod", "node", "service", "unknown")


class TestTraceAvailability:
    def test_march_20_always_available(self):
        extractor = _make_extractor(dates=["2022-03-20"])
        incidents = extractor.extract()
        for inc in incidents:
            assert inc.trace_available is True

    def test_march_21_late_incidents_unavailable(self):
        extractor = _make_extractor(cloudbeds=["cloudbed-2"], dates=["2022-03-21"])
        incidents = extractor.extract()
        late_inc = [
            i for i in incidents
            if i.window_start >= time_str_to_epoch("2022-03-21", "08:00")
        ]
        for inc in late_inc:
            assert inc.trace_available is False


class TestCrossCloudbed:
    def test_both_cloudbeds_separate(self):
        extractor = _make_extractor(cloudbeds=["cloudbed-1", "cloudbed-2"])
        incidents = extractor.extract()
        cloudbeds = set(i.cloudbed for i in incidents)
        assert "cloudbed-1" in cloudbeds
        assert "cloudbed-2" in cloudbeds


class TestStatistics:
    def test_get_statistics(self):
        extractor = _make_extractor()
        incidents = extractor.extract()
        stats = extractor.get_statistics(incidents)
        assert stats["total_incidents"] > 0
        assert "incidents_by_cloudbed" in stats
        assert stats["single_failure"] + stats["multi_failure"] == stats["total_incidents"]
