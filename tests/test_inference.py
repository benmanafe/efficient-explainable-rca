import json
from unittest.mock import MagicMock, patch

import pytest

from src.config import LLMConfig
from src.llm.inference import LLMClient


@pytest.fixture
def llm_config() -> LLMConfig:
    return LLMConfig(
        api_base="https://api.openai.com/v1",
        api_key_env="TEST_OPENAI_API_KEY",
        model_name="gpt-4o",
        max_tokens=4096,
        temperature=0.0,
        request_timeout_s=120,
        max_retries=2,
    )


class TestLLMClientInit:
    def test_missing_api_key_raises(self, llm_config: LLMConfig):
        if "TEST_OPENAI_API_KEY" in __import__("os").environ:
            __import__("os").environ.pop("TEST_OPENAI_API_KEY")
        with pytest.raises(ValueError, match="API key not found"):
            LLMClient(llm_config)

    def test_creates_client_with_key(self, llm_config: LLMConfig):
        __import__("os").environ["TEST_OPENAI_API_KEY"] = "sk-test-key"
        try:
            client = LLMClient(llm_config)
            assert client._model == "gpt-4o"
        finally:
            __import__("os").environ.pop("TEST_OPENAI_API_KEY", None)


class TestLLMClientComplete:
    @patch("src.llm.inference.OpenAI")
    def test_complete_returns_content(self, mock_openai, llm_config: LLMConfig):
        __import__("os").environ["TEST_OPENAI_API_KEY"] = "sk-test"

        mock_instance = MagicMock()
        mock_instance.chat.completions.create.return_value.choices = [
            MagicMock(message=MagicMock(content='{"component": "svc-a"}'))
        ]
        mock_openai.return_value = mock_instance

        try:
            client = LLMClient(llm_config)
            result = client.complete("system", "user")
            assert result == '{"component": "svc-a"}'
        finally:
            __import__("os").environ.pop("TEST_OPENAI_API_KEY", None)

    @patch("src.llm.inference.OpenAI")
    def test_json_mode_added(self, mock_openai, llm_config: LLMConfig):
        __import__("os").environ["TEST_OPENAI_API_KEY"] = "sk-test"

        mock_instance = MagicMock()
        mock_instance.chat.completions.create.return_value.choices = [
            MagicMock(message=MagicMock(content="{}"))
        ]
        mock_openai.return_value = mock_instance

        try:
            client = LLMClient(llm_config)
            client.complete("system", "user", json_mode=True)
            call_kwargs = mock_instance.chat.completions.create.call_args.kwargs
            assert call_kwargs["response_format"] == {"type": "json_object"}
        finally:
            __import__("os").environ.pop("TEST_OPENAI_API_KEY", None)

    @patch("src.llm.inference.OpenAI")
    def test_no_json_mode_when_disabled(self, mock_openai, llm_config: LLMConfig):
        __import__("os").environ["TEST_OPENAI_API_KEY"] = "sk-test"

        mock_instance = MagicMock()
        mock_instance.chat.completions.create.return_value.choices = [
            MagicMock(message=MagicMock(content="text"))
        ]
        mock_openai.return_value = mock_instance

        try:
            client = LLMClient(llm_config)
            client.complete("system", "user", json_mode=False)
            call_kwargs = mock_instance.chat.completions.create.call_args.kwargs
            assert "response_format" not in call_kwargs
        finally:
            __import__("os").environ.pop("TEST_OPENAI_API_KEY", None)

    @patch("src.llm.inference.OpenAI")
    def test_passes_model_and_messages(self, mock_openai, llm_config: LLMConfig):
        __import__("os").environ["TEST_OPENAI_API_KEY"] = "sk-test"

        mock_instance = MagicMock()
        mock_instance.chat.completions.create.return_value.choices = [
            MagicMock(message=MagicMock(content="{}"))
        ]
        mock_openai.return_value = mock_instance

        try:
            client = LLMClient(llm_config)
            client.complete("sys_msg", "usr_msg")
            call_kwargs = mock_instance.chat.completions.create.call_args.kwargs
            assert call_kwargs["model"] == "gpt-4o"
            assert call_kwargs["messages"][0]["role"] == "system"
            assert call_kwargs["messages"][0]["content"] == "sys_msg"
            assert call_kwargs["messages"][1]["role"] == "user"
            assert call_kwargs["messages"][1]["content"] == "usr_msg"
        finally:
            __import__("os").environ.pop("TEST_OPENAI_API_KEY", None)

    @patch("src.llm.inference.OpenAI")
    def test_retry_on_rate_limit(self, mock_openai, llm_config: LLMConfig):
        __import__("os").environ["TEST_OPENAI_API_KEY"] = "sk-test"

        mock_instance = MagicMock()
        mock_success = MagicMock()
        mock_success.choices = [MagicMock(message=MagicMock(content="ok"))]

        from openai import RateLimitError
        rate_limit = RateLimitError(
            message="Rate limited",
            response=MagicMock(status_code=429),
            body=None,
        )

        mock_instance.chat.completions.create.side_effect = [
            rate_limit,
            rate_limit,
            mock_success,
        ]
        mock_openai.return_value = mock_instance

        try:
            client = LLMClient(llm_config)
            result = client.complete("system", "user")
            assert result == "ok"
            assert mock_instance.chat.completions.create.call_count == 3
        finally:
            __import__("os").environ.pop("TEST_OPENAI_API_KEY", None)

    @patch("src.llm.inference.OpenAI")
    def test_retry_on_server_error(self, mock_openai, llm_config: LLMConfig):
        __import__("os").environ["TEST_OPENAI_API_KEY"] = "sk-test"

        mock_instance = MagicMock()
        mock_success = MagicMock()
        mock_success.choices = [MagicMock(message=MagicMock(content="ok"))]

        from openai import APIError
        server_err = APIError(
            message="Server error",
            request=MagicMock(),
            body=None,
        )
        server_err.status_code = 503

        mock_instance.chat.completions.create.side_effect = [
            server_err,
            mock_success,
        ]
        mock_openai.return_value = mock_instance

        try:
            client = LLMClient(llm_config)
            result = client.complete("system", "user")
            assert result == "ok"
        finally:
            __import__("os").environ.pop("TEST_OPENAI_API_KEY", None)

    @patch("src.llm.inference.OpenAI")
    def test_exhausts_retries_then_raises(self, mock_openai, llm_config: LLMConfig):
        __import__("os").environ["TEST_OPENAI_API_KEY"] = "sk-test"

        mock_instance = MagicMock()
        from openai import RateLimitError
        rate_limit = RateLimitError(
            message="Rate limited",
            response=MagicMock(status_code=429),
            body=None,
        )
        mock_instance.chat.completions.create.side_effect = [
            rate_limit,
            rate_limit,
            rate_limit,
        ]
        mock_openai.return_value = mock_instance

        try:
            client = LLMClient(llm_config)
            with pytest.raises(RateLimitError):
                client.complete("system", "user")
        finally:
            __import__("os").environ.pop("TEST_OPENAI_API_KEY", None)
