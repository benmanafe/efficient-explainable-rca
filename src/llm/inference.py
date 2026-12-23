from __future__ import annotations

import logging
import math
import os
import time
from typing import Any

from openai import APIConnectionError, APIError, APITimeoutError, OpenAI, RateLimitError

from src.config import LLMConfig, is_ollama_endpoint

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self, config: LLMConfig):
        api_base = config.api_base
        model = config.model_name

        # If ollama_model is set, switch to Ollama endpoint and model
        if config.ollama_model:
            api_base = config.ollama_base
            model = config.ollama_model

        api_key = os.environ.get(config.api_key_env) or "ollama"

        # Warn if using OpenAI endpoint without a real key
        if not is_ollama_endpoint(api_base) and api_key == "ollama":
            raise ValueError(
                f"API key not found in environment variable: {config.api_key_env}. "
                f"Set it, or use --ollama / configure ollama_model in config.yaml "
                f"to run with a local model."
            )

        self._client = OpenAI(
            api_key=api_key,
            base_url=api_base,
            timeout=config.request_timeout_s,
            max_retries=0,
        )
        self._model = model
        self._max_tokens = config.max_tokens
        self._temperature = config.temperature
        self._max_retries = config.max_retries
        self._is_ollama = is_ollama_endpoint(api_base)
        self._tpm = config.tokens_per_minute
        self._num_ctx = getattr(config, "num_ctx", 8192)
        self._token_usage: list[tuple[float, int]] = []

    def _rate_limit(self, estimated_tokens: int) -> None:
        if self._tpm <= 0:
            return
        now = time.perf_counter()
        window = 60.0
        self._token_usage = [(ts, tk) for ts, tk in self._token_usage if now - ts < window]
        total_in_window = sum(tk for _, tk in self._token_usage)

        if total_in_window + estimated_tokens > self._tpm:
            oldest_in_window = min(ts for ts, _ in self._token_usage) if self._token_usage else now
            wait_time = oldest_in_window + window - now + 0.5
            if wait_time > 0:
                logger.info("Rate limiting: waiting %.1fs (TPM limit: %d)", wait_time, self._tpm)
                time.sleep(wait_time)
            now = time.perf_counter()
            self._token_usage = [(ts, tk) for ts, tk in self._token_usage if now - ts < window]
        self._token_usage.append((now, estimated_tokens))

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = True,
    ) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        kwargs: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
        }
        if json_mode and not self._is_ollama:
            kwargs["response_format"] = {"type": "json_object"}
        if self._is_ollama:
            # Ollama silently truncates the prompt to its default window (4096
            # on small GPUs) unless num_ctx is raised explicitly.
            kwargs["extra_body"] = {"options": {"num_ctx": self._num_ctx}}

        estimated = max(1, math.ceil((len(user_prompt) + len(system_prompt)) / 3))
        self._rate_limit(estimated_tokens=estimated)

        t_start = time.perf_counter()
        last_exception: Exception | None = None

        for attempt in range(self._max_retries + 1):
            try:
                response = self._client.chat.completions.create(**kwargs)
                latency = (time.perf_counter() - t_start) * 1000
                logger.info(
                    "LLM request completed in %.0fms (attempt %d/%d)",
                    latency, attempt + 1, self._max_retries + 1,
                )
                return response.choices[0].message.content or ""

            except RateLimitError as e:
                last_exception = e
                if attempt < self._max_retries:
                    wait = 2 ** attempt
                    logger.warning(
                        "Rate limited (attempt %d/%d). Retrying in %ds.",
                        attempt + 1, self._max_retries + 1, wait,
                    )
                    time.sleep(wait)
                else:
                    raise

            except APITimeoutError as e:
                last_exception = e
                if attempt < self._max_retries:
                    wait = 2 ** attempt
                    logger.warning(
                        "Timeout (attempt %d/%d). Retrying in %ds.",
                        attempt + 1, self._max_retries + 1, wait,
                    )
                    time.sleep(wait)
                else:
                    raise

            except APIConnectionError as e:
                last_exception = e
                if attempt < self._max_retries:
                    wait = 2 ** attempt
                    logger.warning(
                        "Connection error (attempt %d/%d). Retrying in %ds.",
                        attempt + 1, self._max_retries + 1, wait,
                    )
                    time.sleep(wait)
                else:
                    raise

            except APIError as e:
                last_exception = e
                if attempt < self._max_retries and 500 <= (e.status_code or 0) < 600:
                    wait = 2 ** attempt
                    logger.warning(
                        "Server error %d (attempt %d/%d). Retrying in %ds.",
                        e.status_code, attempt + 1, self._max_retries + 1, wait,
                    )
                    time.sleep(wait)
                else:
                    raise

        raise RuntimeError(
            f"LLM request failed after {self._max_retries + 1} attempts."
        ) from last_exception
