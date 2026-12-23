from __future__ import annotations

from pathlib import Path
from typing import Any

from src.data.types import Incident, IncidentLabel, TaskType
from src.data.parser import QueryParser, RecordParser
from src.data.canonicalizer import ComponentCanonicalizer
from src.utils.time_utils import (
    expand_window,
    epoch_to_date_str,
    epoch_to_datetime,
    is_trace_available,
)


class IncidentExtractor:
    def __init__(
        self,
        dataset_root: str | Path,
        pre_window_minutes: int = 30,
        cloudbeds: list[str] | None = None,
        dates: list[str] | None = None,
        canonicalizer: ComponentCanonicalizer | None = None,
    ):
        self._pre_window_minutes = pre_window_minutes
        self._cloudbeds = cloudbeds if cloudbeds is not None else ["cloudbed-1", "cloudbed-2"]
        self._dates = dates if dates is not None else ["2022-03-20", "2022-03-21"]
        self._dataset_root = dataset_root
        self._canonicalizer = canonicalizer or ComponentCanonicalizer(dataset_root)

    def extract(self) -> list[Incident]:
        raw_queries = QueryParser.parse_all(self._dataset_root, self._cloudbeds)
        all_labels = RecordParser.parse_all(self._dataset_root, self._cloudbeds)

        incidents: list[Incident] = []
        for cloudbed in self._cloudbeds:
            queries = raw_queries.get(cloudbed, [])
            labels = all_labels.get(cloudbed, [])
            grouped = self._deduplicate(queries)
            for key, group in grouped.items():
                incident = self._build_incident(cloudbed, group, labels, key)
                incidents.append(incident)
        return incidents

    def _deduplicate(
        self, queries: list[dict[str, Any]]
    ) -> dict[tuple[str, str, int], list[dict[str, Any]]]:
        groups: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
        for q in queries:
            date = q.get("date")
            w_start = q.get("window_start")
            if not date or w_start is None:
                continue
            if date not in self._dates:
                continue
            key = (q.get("cloudbed", ""), date, w_start)
            groups.setdefault(key, []).append(q)
        return groups

    def _build_incident(
        self,
        cloudbed: str,
        group: list[dict[str, Any]],
        all_labels: list[IncidentLabel],
        key: tuple[str, str, int],
    ) -> Incident:
        _, date, w_start = key
        w_end = self._resolve_window_end(group, w_start)
        telem_start, telem_end = expand_window(w_start, w_end, self._pre_window_minutes)

        task_types: list[TaskType] = []
        instructions: list[str] = []
        failure_count = 1
        for q in group:
            try:
                tt = TaskType.from_str(q.get("task_index", ""))
                if tt not in task_types:
                    task_types.append(tt)
            except ValueError:
                pass
            instr = q.get("instruction", "")
            if instr and instr not in instructions:
                instructions.append(instr)
            fc = q.get("failure_count", 1) or 1
            if fc > failure_count:
                failure_count = fc

        task_types.sort(key=lambda t: t.value)
        time_str = epoch_to_datetime(w_start)
        hhmm = time_str[11:16].replace(":", "")
        incident_id = f"{cloudbed}_{date}_{hhmm}"

        matching_labels = self._find_matching_labels(all_labels, w_start, w_end)
        deduped_labels = self._deduplicate_labels(matching_labels)

        trace_avail = is_trace_available(date, telem_end)

        return Incident(
            incident_id=incident_id,
            cloudbed=cloudbed,
            date=date,
            window_start=w_start,
            window_end=w_end,
            telemetry_start=telem_start,
            telemetry_end=telem_end,
            task_types=task_types,
            labels=deduped_labels,
            trace_available=trace_avail,
            failure_count=failure_count,
            original_instructions=instructions,
        )

    def _resolve_window_end(self, group: list[dict[str, Any]], w_start: int) -> int:
        w_end_candidates = [q.get("window_end") for q in group
                           if q.get("window_end") is not None]
        if w_end_candidates:
            return max(w_end_candidates)
        return w_start + self._pre_window_minutes * 60

    @staticmethod
    def _find_matching_labels(
        labels: list[IncidentLabel], w_start: int, w_end: int
    ) -> list[IncidentLabel]:
        return [l for l in labels if w_start <= l.timestamp <= w_end]

    @staticmethod
    def _deduplicate_labels(labels: list[IncidentLabel]) -> list[IncidentLabel]:
        seen: set[tuple[str, str, int]] = set()
        deduped: list[IncidentLabel] = []
        for l in labels:
            key = (l.component, l.reason, l.timestamp)
            if key not in seen:
                seen.add(key)
                deduped.append(l)
        return deduped

    def get_statistics(self, incidents: list[Incident]) -> dict[str, Any]:
        total = len(incidents)
        by_cloudbed: dict[str, int] = {}
        single_failure = 0
        multi_failure = 0
        for inc in incidents:
            by_cloudbed[inc.cloudbed] = by_cloudbed.get(inc.cloudbed, 0) + 1
            if inc.failure_count == 1:
                single_failure += 1
            else:
                multi_failure += 1
        return {
            "total_incidents": total,
            "incidents_by_cloudbed": by_cloudbed,
            "single_failure": single_failure,
            "multi_failure": multi_failure,
        }
