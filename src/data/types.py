from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class TaskType(Enum):
    TIME_ONLY = "task_1"
    REASON_ONLY = "task_2"
    COMPONENT_ONLY = "task_3"
    TIME_REASON = "task_4"
    TIME_COMPONENT = "task_5"
    COMPONENT_REASON = "task_6"
    ALL_THREE = "task_7"

    @classmethod
    def from_str(cls, value: str) -> TaskType:
        for member in cls:
            if member.value == value:
                return member
        raise ValueError(f"Unknown task type: {value}")


@dataclass
class IncidentLabel:
    component: str
    reason: str
    timestamp: int
    level: str

    def __post_init__(self) -> None:
        valid_levels = {"pod", "node", "service", "unknown"}
        if self.level not in valid_levels:
            self.level = "unknown"


@dataclass
class Incident:
    incident_id: str
    cloudbed: str
    date: str
    window_start: int
    window_end: int
    telemetry_start: int
    telemetry_end: int
    task_types: list[TaskType] = field(default_factory=list)
    labels: list[IncidentLabel] = field(default_factory=list)
    trace_available: bool = True
    failure_count: int = 1
    original_instructions: list[str] = field(default_factory=list)


@dataclass
class TelemetryWindow:
    cloudbed: str
    t_start: int
    t_end: int
    traces: list[dict[str, Any]] = field(default_factory=list)
    metrics_container: list[dict[str, Any]] = field(default_factory=list)
    metrics_node: list[dict[str, Any]] = field(default_factory=list)
    metrics_service: list[dict[str, Any]] = field(default_factory=list)
    metrics_runtime: list[dict[str, Any]] = field(default_factory=list)
    metrics_mesh: list[dict[str, Any]] = field(default_factory=list)
    logs_proxy: list[dict[str, Any]] = field(default_factory=list)
    logs_service: list[dict[str, Any]] = field(default_factory=list)

    def total_rows(self) -> int:
        return (
            len(self.traces)
            + len(self.metrics_container)
            + len(self.metrics_node)
            + len(self.metrics_service)
            + len(self.metrics_runtime)
            + len(self.metrics_mesh)
            + len(self.logs_proxy)
            + len(self.logs_service)
        )

