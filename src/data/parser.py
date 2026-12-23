from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from src.data.types import IncidentLabel, TaskType
from src.utils.time_utils import parse_window_from_instruction, epoch_to_date_str
from src.utils.io_utils import get_query_path, get_record_path, verify_file


_WINDOW_PATTERN = re.compile(
    r"March (20|21), 2022, from (\d{2}:\d{2}) to (\d{2}:\d{2})"
)

_FAILURE_COUNT_PATTERN = re.compile(r"(one|two|1|2)\s+failur", re.IGNORECASE)


class QueryParser:
    def __init__(self, encoding: str = "utf-8"):
        self._encoding = encoding

    def parse(self, cloudbed: str, dataset_root: str | Path) -> list[dict[str, Any]]:
        path = get_query_path(dataset_root, cloudbed)
        if not verify_file(path):
            return []
        return self._parse_file(path)

    def _parse_file(self, path: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        with open(path, "r", encoding=self._encoding, newline="") as f:
            reader = csv.reader(f)
            header = next(reader, None)
            if header is None:
                return rows
            expected = [h.strip() for h in header]
            for row in reader:
                if len(row) < 3:
                    continue
                record = {
                    "task_index": row[0].strip(),
                    "instruction": row[1].strip(),
                    "scoring_points": row[2].strip() if len(row) > 2 else "",
                    "cloudbed": None,
                    "date": None,
                    "window_start": None,
                    "window_end": None,
                    "failure_count": None,
                }
                rows.append(record)
        return rows

    def enrich(self, rows: list[dict[str, Any]], cloudbed: str) -> list[dict[str, Any]]:
        for row in rows:
            row["cloudbed"] = cloudbed
            instr = row["instruction"]
            try:
                date_str, w_start, w_end = parse_window_from_instruction(instr)
            except ValueError:
                date_str, w_start, w_end = None, None, None
            row["date"] = date_str
            row["window_start"] = w_start
            row["window_end"] = w_end
            row["failure_count"] = self._extract_failure_count(instr)
        return rows

    @staticmethod
    def _extract_failure_count(instruction: str) -> int:
        match = _FAILURE_COUNT_PATTERN.search(instruction)
        if match:
            val = match.group(1).lower()
            if val in ("two", "2"):
                return 2
        return 1

    @staticmethod
    def parse_all(dataset_root: str | Path,
                  cloudbeds: list[str]) -> dict[str, list[dict[str, Any]]]:
        parser = QueryParser()
        result: dict[str, list[dict[str, Any]]] = {}
        for cb in cloudbeds:
            rows = parser.parse(cb, dataset_root)
            enriched = parser.enrich(rows, cb)
            result[cb] = enriched
        return result


class RecordParser:
    def __init__(self, encoding: str = "utf-8"):
        self._encoding = encoding

    def parse(self, cloudbed: str, dataset_root: str | Path) -> list[IncidentLabel]:
        path = get_record_path(dataset_root, cloudbed)
        if not verify_file(path):
            return []
        labels: list[IncidentLabel] = []
        with open(path, "r", encoding=self._encoding, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                try:
                    label = IncidentLabel(
                        component=row.get("component", "").strip(),
                        reason=row.get("reason", "").strip(),
                        timestamp=int(row.get("timestamp", "0").strip()),
                        level=row.get("level", "unknown").strip(),
                    )
                except (ValueError, KeyError):
                    continue
                labels.append(label)
        return labels

    @staticmethod
    def parse_all(dataset_root: str | Path,
                  cloudbeds: list[str]) -> dict[str, list[IncidentLabel]]:
        parser = RecordParser()
        return {cb: parser.parse(cb, dataset_root) for cb in cloudbeds}
