from __future__ import annotations

from src.data.types import TaskType


SYSTEM_PROMPT = """You are a site reliability engineer analyzing a cloud service incident.
Structured evidence is provided below, including ranked suspects with explainable
feature contributions.

Rules:
- The true root cause is one of the TOP SUSPECTS listed below.
  Do NOT invent components not in this list.
- Positive SHAP values mean that feature increases root cause likelihood.
- Edge error rates >1% indicate propagation paths.
- Leaf services (deepest in the call graph) are more likely root causes
  than entry-point services.

Output ONLY a JSON object with no other text. Do NOT include
any reasoning, analysis, tags, or explanation outside the JSON.
The JSON must contain exactly these keys:
- "component": the root cause component name (service, pod, or node)
- "timestamp": the root cause occurrence time in YYYY-MM-DD HH:MM:SS format
- "reason": the root cause reason (e.g. "container CPU load", "node memory consumption")
- "explanation": a concise 2-3 sentence explanation linking the evidence to your conclusion"""

FEW_SHOT_EXAMPLE = """
Example incident: cloudbed-1_2022-03-20_0900
  Top suspect: shippingservice-1 (prob: 0.865)
    Evidence: container_fs_writes_MB (+0.04), container_memory_failures (+0.03),
    depth=3, leaf service
  Correct answer:
  {"component": "shippingservice-1", "timestamp": "2022-03-20 09:09:06",
   "reason": "container read I/O load",
   "explanation": "shippingservice-1 shows elevated container filesystem writes (+0.04 SHAP) and memory failures (+0.03 SHAP). As a leaf service at depth 3, it is the most likely root cause. The anomaly is consistent with a container read I/O bottleneck."}
"""

_TASK_TARGETS = {
    TaskType.TIME_ONLY: "Identify the root cause occurrence datetime.",
    TaskType.REASON_ONLY: "Identify the root cause reason.",
    TaskType.COMPONENT_ONLY: "Identify the root cause component.",
    TaskType.TIME_REASON: "Identify the root cause occurrence datetime and reason.",
    TaskType.TIME_COMPONENT: "Identify the root cause occurrence datetime and component.",
    TaskType.COMPONENT_REASON: "Identify the root cause component and reason.",
    TaskType.ALL_THREE: "Identify the root cause component, occurrence datetime, and reason.",
}

JSON_SCHEMA = """{
  "component": "...",
  "timestamp": "YYYY-MM-DD HH:MM:SS",
  "reason": "...",
  "explanation": "..."
}"""


def build_user_prompt(
    context: str,
    task_type: TaskType,
    original_instruction: str | None = None,
    include_example: bool = True,
) -> str:
    target = _TASK_TARGETS.get(task_type, "Identify the root cause.")
    parts = [context.strip(), "", f"Task: {target}"]
    if original_instruction:
        parts.append(f"Original instruction: {original_instruction.strip()}")
    if include_example:
        parts.extend(["", "Reference example:", FEW_SHOT_EXAMPLE.strip()])
    parts.extend([
        "",
        "Respond ONLY with valid JSON matching this schema:",
        JSON_SCHEMA,
    ])
    return "\n".join(parts)
