from __future__ import annotations

import re
from pathlib import Path

_NODE_PATTERN = re.compile(r"^node-\d+$")
_NODE_PREFIX_PATTERN = re.compile(r"^node-\d+\.(.+)")
_PORT_SUFFIX_PATTERN = re.compile(r"^(.*)\.ts:\d+$")
_GRPC_SUFFIX_PATTERN = re.compile(r"^(.*)-grpc$")
_POD_SUFFIX_PATTERN = re.compile(r"^(.+)-\d+$")


class ComponentCanonicalizer:
    def __init__(self, dataset_root: str | Path | None = None,
                 preload: bool = True):
        self._mapping: dict[str, str] = {}
        self._level_cache: dict[str, str] = {}
        dataset_root = str(dataset_root) if dataset_root else ""

    def canonicalize(self, raw: str) -> str:
        if raw in self._mapping:
            return self._mapping[raw]
        result = self._apply_rules(raw)
        self._mapping[raw] = result
        return result

    def _apply_rules(self, raw: str) -> str:
        candidate = raw.strip()
        match = _NODE_PREFIX_PATTERN.match(candidate)
        if match:
            candidate = match.group(1)
        match = _PORT_SUFFIX_PATTERN.match(candidate)
        if match:
            candidate = match.group(1)
        match = _GRPC_SUFFIX_PATTERN.match(candidate)
        if match:
            candidate = match.group(1)
        return candidate

    def get_level(self, component: str) -> str:
        if component in self._level_cache:
            return self._level_cache[component]
        result = self._infer_level(component)
        self._level_cache[component] = result
        return result

    def _infer_level(self, component: str) -> str:
        clean = component.strip()
        if _NODE_PATTERN.match(clean):
            return "node"
        match = _POD_SUFFIX_PATTERN.match(clean)
        if match:
            return "pod"
        return "service"

    def register_known(self, raw: str, canonical: str, level: str | None = None) -> None:
        self._mapping[raw] = canonical
        if level:
            self._level_cache[canonical] = level
