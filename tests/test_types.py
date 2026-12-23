from src.data.types import TaskType, IncidentLabel, Incident


class TestTaskType:
    def test_from_str_valid(self):
        assert TaskType.from_str("task_1") == TaskType.TIME_ONLY
        assert TaskType.from_str("task_7") == TaskType.ALL_THREE

    def test_from_str_invalid(self):
        try:
            TaskType.from_str("task_99")
            assert False, "Expected ValueError"
        except ValueError:
            pass

    def test_enum_values(self):
        assert TaskType.TIME_ONLY.value == "task_1"
        assert TaskType.COMPONENT_ONLY.value == "task_3"
        assert TaskType.ALL_THREE.value == "task_7"


class TestIncidentLabel:
    def test_valid_levels(self):
        label = IncidentLabel(
            component="shippingservice-1",
            reason="container read I/O load",
            timestamp=1647738546,
            level="pod",
        )
        assert label.level == "pod"

    def test_invalid_level_defaults(self):
        label = IncidentLabel(
            component="test",
            reason="test",
            timestamp=0,
            level="invalid",
        )
        assert label.level == "unknown"


class TestIncident:
    def test_minimal_construction(self):
        inc = Incident(
            incident_id="cloudbed-1_2022-03-20_0900",
            cloudbed="cloudbed-1",
            date="2022-03-20",
            window_start=1000,
            window_end=2000,
            telemetry_start=500,
            telemetry_end=2000,
        )
        assert inc.incident_id == "cloudbed-1_2022-03-20_0900"
        assert inc.failure_count == 1
        assert inc.trace_available is True
        assert len(inc.task_types) == 0
        assert len(inc.labels) == 0
