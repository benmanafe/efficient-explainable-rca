from __future__ import annotations

import json
import re
from typing import Any

from src.data.types import Incident
from src.graph.evidence_graph import EvidenceGraph
from src.utils.time_utils import datetime_to_epoch


class ResponseParser:
    @staticmethod
    def parse(response: str) -> dict[str, str]:
        cleaned = response.strip()
        cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL)
        cleaned = re.sub(r"<thought>.*?</thought>", "", cleaned, flags=re.DOTALL)

        fence_pattern = r"```(?:json)?\s*\n?(.*?)\n?```"
        match = re.search(fence_pattern, cleaned, re.DOTALL)
        if match:
            cleaned = match.group(1).strip()

        brace_start = cleaned.find("{")
        brace_end = cleaned.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            cleaned = cleaned[brace_start : brace_end + 1]

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        cleaned = re.sub(r",\s*}", "}", cleaned)
        cleaned = re.sub(r",\s*\]", "]", cleaned)

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        cleaned = re.sub(r"'", '"', cleaned)

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        cleaned = re.sub(
            r'(\s*{\s*|\s*,\s*)(\w+)(\s*:\s*)',
            r'\1"\2"\3',
            cleaned,
        )

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        return {"component": "", "timestamp": "", "reason": "", "explanation": ""}

    @staticmethod
    def validate(
        parsed: dict[str, str],
        graph: EvidenceGraph | None = None,
        incident: Incident | None = None,
    ) -> list[str]:
        errors: list[str] = []

        component = parsed.get("component", "")
        if not component:
            errors.append("Missing or empty predicted component")
        elif graph is not None and component not in graph.nodes:
            errors.append(
                f"Predicted component '{component}' not found in graph nodes"
            )

        reason = parsed.get("reason", "")
        if not reason:
            errors.append("Missing or empty predicted reason")

        timestamp = parsed.get("timestamp", "")
        if not timestamp:
            errors.append("Missing or empty predicted timestamp")
        elif incident is not None:
            try:
                ts = datetime_to_epoch(timestamp)
                if ts < incident.window_start or ts > incident.window_end:
                    errors.append(
                        f"Predicted timestamp {timestamp} is outside incident window "
                        f"({incident.window_start} - {incident.window_end})"
                    )
            except (ValueError, OSError):
                errors.append(
                    f"Predicted timestamp '{timestamp}' is not a valid datetime"
                )

        return errors
