"""Shared rule for matching a predicted component against a ground-truth label.

OpenRCA labels a fault at one of three levels: a pod (``cartservice-0``), a
whole service (``cartservice``) or a host (``node-6``). The Evidence Graph only
has pod-level nodes, so an exact string comparison can never match a
service-level label even when the prediction is one of that service's pods.

Rules (case-insensitive):
  * identical names always match;
  * a service-level label matches every pod of that service, including the
    extra replica deployment (``cartservice2-0`` belongs to ``cartservice``);
  * pod-level and host-level labels only match themselves.
"""

from __future__ import annotations

import re
from typing import Iterable

_POD_SUFFIX = re.compile(r"-\d+$")
_REPLICA_POD_SUFFIX = re.compile(r"\d*-\d+$")
_HOST = re.compile(r"^node-\d+$")


def _norm(value: object) -> str:
    return str(value).strip().lower()


def is_service_level(label: str) -> bool:
    label = _norm(label)
    return bool(label) and not _HOST.match(label) and not _POD_SUFFIX.search(label)


def service_of(component: str) -> str:
    """``cartservice2-0`` -> ``cartservice``; non-pod names are returned as-is."""
    component = _norm(component)
    if _HOST.match(component):
        return component
    return _REPLICA_POD_SUFFIX.sub("", component)


def component_matches(predicted: object, label: object) -> bool:
    pred, gt = _norm(predicted), _norm(label)
    if not pred or not gt:
        return False
    if pred == gt:
        return True
    return is_service_level(gt) and service_of(pred) == gt


def any_component_match(predicted: object, labels: Iterable[object]) -> bool:
    return any(component_matches(predicted, gt) for gt in labels)
