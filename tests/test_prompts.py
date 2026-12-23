from src.data.types import TaskType
from src.llm.prompts import (
    JSON_SCHEMA,
    SYSTEM_PROMPT,
    build_user_prompt,
)


class TestSystemPrompt:
    def test_system_prompt_is_string(self):
        assert isinstance(SYSTEM_PROMPT, str)
        assert len(SYSTEM_PROMPT) > 50

    def test_system_prompt_mentions_json(self):
        assert "JSON" in SYSTEM_PROMPT

    def test_system_prompt_mentions_sre(self):
        assert "site reliability engineer" in SYSTEM_PROMPT


class TestBuildUserPrompt:
    def test_task_1_asks_for_time(self):
        prompt = build_user_prompt("context", TaskType.TIME_ONLY)
        assert "datetime" in prompt.lower() or "time" in prompt.lower()

    def test_task_2_asks_for_reason(self):
        prompt = build_user_prompt("context", TaskType.REASON_ONLY)
        assert "reason" in prompt.lower()

    def test_task_3_asks_for_component(self):
        prompt = build_user_prompt("context", TaskType.COMPONENT_ONLY)
        assert "component" in prompt.lower()

    def test_task_4_asks_for_time_and_reason(self):
        prompt = build_user_prompt("context", TaskType.TIME_REASON)
        assert "datetime" in prompt.lower() or "time" in prompt.lower()
        assert "reason" in prompt.lower()

    def test_task_5_asks_for_time_and_component(self):
        prompt = build_user_prompt("context", TaskType.TIME_COMPONENT)
        assert "component" in prompt.lower()
        assert "datetime" in prompt.lower() or "time" in prompt.lower()

    def test_task_6_asks_for_component_and_reason(self):
        prompt = build_user_prompt("context", TaskType.COMPONENT_REASON)
        assert "component" in prompt.lower()
        assert "reason" in prompt.lower()

    def test_task_7_asks_for_all_three(self):
        prompt = build_user_prompt("context", TaskType.ALL_THREE)
        assert "component" in prompt.lower()
        assert "reason" in prompt.lower()
        assert "datetime" in prompt.lower() or "time" in prompt.lower()

    def test_includes_context(self):
        prompt = build_user_prompt("CUSTOM_CONTEXT_HERE", TaskType.COMPONENT_ONLY)
        assert "CUSTOM_CONTEXT_HERE" in prompt

    def test_original_instruction_included(self):
        prompt = build_user_prompt("ctx", TaskType.COMPONENT_ONLY, "Find the failing service")
        assert "Find the failing service" in prompt

    def test_original_instruction_optional(self):
        prompt = build_user_prompt("ctx", TaskType.COMPONENT_ONLY)
        assert "Original instruction" not in prompt

    def test_json_schema_in_prompt(self):
        prompt = build_user_prompt("ctx", TaskType.COMPONENT_ONLY)
        assert '"component"' in prompt

    def test_prompt_is_parseable(self):
        prompt = build_user_prompt("ctx", TaskType.ALL_THREE)
        assert prompt.count("{") == prompt.count("}")

    def test_different_task_types_produce_different_prompts(self):
        p1 = build_user_prompt("ctx", TaskType.TIME_ONLY)
        p2 = build_user_prompt("ctx", TaskType.COMPONENT_ONLY)
        assert p1 != p2


class TestJSONSchema:
    def test_schema_contains_required_keys(self):
        for key in ("component", "timestamp", "reason", "explanation"):
            assert key in JSON_SCHEMA

    def test_schema_is_valid_json(self):
        import json
        parsed = json.loads(JSON_SCHEMA)
        assert isinstance(parsed, dict)
