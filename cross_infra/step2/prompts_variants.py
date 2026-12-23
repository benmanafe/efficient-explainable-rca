from __future__ import annotations

from src.data.types import TaskType

SYSTEM_PROMPT_R1 = """You are a site reliability engineer analyzing a cloud service incident.
Structured evidence is provided below, including ranked suspects with explainable
feature contributions.

Rules:
- The true root cause is one of the five candidates listed under TOP SUSPECTS.
  Do NOT select a candidate outside 1-5.
- Positive SHAP values mean that feature increases root cause likelihood.
- Edge error rates >1% indicate propagation paths.
- Leaf services (deepest in the call graph) are more likely root causes
  than entry-point services.

Output ONLY a JSON object with no other text. Do NOT include
any reasoning, analysis, tags, or explanation outside the JSON.
The JSON must contain exactly these keys:
- "candidate_number": the integer 1-5 of the candidate you select as the root cause
- "timestamp": the root cause occurrence time in YYYY-MM-DD HH:MM:SS format
- "reason": the root cause reason (e.g. "container CPU load", "node memory consumption")
- "explanation": a concise 2-3 sentence explanation linking the evidence to your conclusion"""

SYSTEM_PROMPT_R2 = """You are a site reliability engineer analyzing a cloud service incident.
Structured evidence is provided below, including ranked suspects with explainable
feature contributions.

Rules:
- The true root cause is one of the five candidates listed under TOP SUSPECTS.
  Do NOT select a candidate outside 1-5.
- Candidates are ordered by a validated ranking model. Keep candidate 1 unless the evidence clearly shows that a lower-ranked candidate is the origin of the failure rather than a downstream symptom.
- Positive SHAP values mean that feature increases root cause likelihood.
- Edge error rates >1% indicate propagation paths.

Output ONLY a JSON object with no other text. Do NOT include
any reasoning, analysis, tags, or explanation outside the JSON.
The JSON must contain exactly these keys:
- "candidate_number": the integer 1-5 of the candidate you select as the root cause
- "timestamp": the root cause occurrence time in YYYY-MM-DD HH:MM:SS format
- "reason": the root cause reason (e.g. "container CPU load", "node memory consumption")
- "explanation": a concise 2-3 sentence explanation linking the evidence to your conclusion"""

SYSTEM_PROMPTS = {
    "R1": SYSTEM_PROMPT_R1,
    "R2": SYSTEM_PROMPT_R2,
    "R3": SYSTEM_PROMPT_R2,
}

TASK_TARGETS = {
    TaskType.TIME_ONLY: "Identify the root cause occurrence datetime.",
    TaskType.REASON_ONLY: "Identify the root cause reason.",
    TaskType.COMPONENT_ONLY: "Identify the root cause component.",
    TaskType.TIME_REASON: "Identify the root cause occurrence datetime and reason.",
    TaskType.TIME_COMPONENT: "Identify the root cause occurrence datetime and component.",
    TaskType.COMPONENT_REASON: "Identify the root cause component and reason.",
    TaskType.ALL_THREE: "Identify the root cause component, occurrence datetime, and reason.",
}

JSON_SCHEMA = """{
  "candidate_number": 1,
  "timestamp": "YYYY-MM-DD HH:MM:SS",
  "reason": "...",
  "explanation": "..."
}"""


def system_prompt(config_name: str) -> str:
    return SYSTEM_PROMPTS[config_name]


def task_target(task_type: TaskType) -> str:
    return TASK_TARGETS.get(task_type, "Identify the root cause.")


def build_user_prompt(
    context: str,
    task_type: TaskType,
    original_instruction: str | None = None,
) -> str:
    parts = [context.strip(), "", f"Task: {task_target(task_type)}"]
    if original_instruction:
        parts.append(f"Original instruction: {original_instruction.strip()}")
    parts.extend([
        "",
        "Respond ONLY with valid JSON matching this schema:",
        JSON_SCHEMA,
    ])
    return "\n".join(parts)
