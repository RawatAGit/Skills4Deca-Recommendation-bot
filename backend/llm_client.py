"""Thin DeepSeek client wrapper: JSON/text calls, one retry, usage telemetry."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Type

from openai import OpenAI
from pydantic import BaseModel, ValidationError

from backend.config import (
    LLM_MAX_TOKENS,
    LLM_TIMEOUT_SECONDS,
    Settings,
    get_settings,
)


class LLMConfigurationError(RuntimeError):
    """Raised when the DeepSeek API key is missing."""


class LLMInvocationError(RuntimeError):
    """Raised when the LLM cannot produce a valid structured response."""


def normalize_json_content(content: str) -> str:
    """Strip markdown fences / stray prose wrappers from a JSON payload."""

    if not content:
        return ""
    cleaned = content.strip()
    if cleaned.startswith("```"):
        parts = cleaned.split("```")
        if len(parts) >= 3:
            cleaned = parts[1]
        else:
            cleaned = cleaned.replace("```", "")
        cleaned = cleaned.strip()
    if cleaned.lower().startswith("json"):
        cleaned = cleaned[4:].strip()
    return cleaned


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


@dataclass
class UsageInfo:
    """Token usage for one or more LLM calls."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0

    def add(self, other: "UsageInfo") -> "UsageInfo":
        self.calls += other.calls
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.prompt_cache_hit_tokens += other.prompt_cache_hit_tokens
        self.prompt_cache_miss_tokens += other.prompt_cache_miss_tokens
        return self

    def to_dict(self, total_llm_calls: Optional[int] = None) -> Dict[str, int]:
        return {
            "total_llm_calls": self.calls if total_llm_calls is None else total_llm_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "prompt_cache_hit_tokens": self.prompt_cache_hit_tokens,
            "prompt_cache_miss_tokens": self.prompt_cache_miss_tokens,
        }


@dataclass
class LLMResult:
    """Raw completion plus usage metadata."""

    content: str
    usage: UsageInfo = field(default_factory=UsageInfo)


def extract_usage(usage: Any) -> UsageInfo:
    """Extract DeepSeek cache telemetry with OpenAI-compatible fallbacks."""

    prompt_tokens = int(_get(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(_get(usage, "completion_tokens", 0) or 0)

    cache_hit = _get(usage, "prompt_cache_hit_tokens", None)
    if cache_hit is None:
        details = _get(usage, "prompt_tokens_details", None)
        cache_hit = _get(details, "cached_tokens", 0) if details else 0

    cache_miss = _get(usage, "prompt_cache_miss_tokens", None)
    if cache_miss is None:
        cache_miss = max(0, prompt_tokens - int(cache_hit or 0))

    return UsageInfo(
        calls=1,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        prompt_cache_hit_tokens=int(cache_hit or 0),
        prompt_cache_miss_tokens=int(cache_miss or 0),
    )


class DeepSeekLLM:
    """Lazily-initialised OpenAI-SDK client pointed at DeepSeek."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        client: Optional[Any] = None,
    ):
        self.settings = settings or get_settings()
        self._client = client

    @property
    def configured(self) -> bool:
        return bool(self.settings.deepseek_api_key) or self._client is not None

    @property
    def model(self) -> str:
        return self.settings.deepseek_model

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.settings.deepseek_api_key:
            raise LLMConfigurationError(
                "DEEPSEEK_API_KEY is not configured. Add it to your local .env "
                "file to enable recommendations."
            )
        self._client = OpenAI(
            api_key=self.settings.deepseek_api_key,
            base_url=self.settings.deepseek_base_url,
        )
        return self._client

    def complete(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = LLM_MAX_TOKENS,
        json_mode: bool = True,
    ) -> LLMResult:
        client = self._ensure_client()
        request_kwargs: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timeout": LLM_TIMEOUT_SECONDS,
        }
        if json_mode:
            request_kwargs["response_format"] = {"type": "json_object"}
        if self.settings.disable_thinking:
            request_kwargs["extra_body"] = {
                "chat_template_kwargs": {"thinking": False}
            }
        response = client.chat.completions.create(**request_kwargs)
        content = response.choices[0].message.content or ""
        return LLMResult(content=content, usage=extract_usage(response.usage))


_default_llm: Optional[DeepSeekLLM] = None
_default_key: Optional[tuple] = None


def get_default_llm() -> DeepSeekLLM:
    """Return a process-wide client, recreated if env settings change."""

    global _default_llm, _default_key
    settings = get_settings()
    key = (
        settings.deepseek_api_key,
        settings.deepseek_base_url,
        settings.deepseek_model,
        settings.disable_thinking,
    )
    if _default_llm is None or _default_key != key:
        _default_llm = DeepSeekLLM(settings=settings)
        _default_key = key
    return _default_llm


def call_structured(
    llm: Any,
    system_prompt: str,
    user_prompt: str,
    schema: Type[BaseModel],
    temperature: float = 0.1,
    max_tokens: int = LLM_MAX_TOKENS,
    sleep_fn=time.sleep,
) -> tuple[BaseModel, UsageInfo]:
    """Call the LLM and validate JSON against ``schema``.

    Retries at most once (0.5s backoff) on JSON/validation errors or transient
    API failures.  Usage is summed across attempts.
    """

    total_usage = UsageInfo()
    calls_made = 0
    last_error: Optional[Exception] = None

    for attempt in range(2):
        try:
            calls_made += 1
            result = llm.complete(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            total_usage.add(result.usage)
            data = json.loads(normalize_json_content(result.content))
            validated = schema.model_validate(data)
            total_usage.calls = calls_made
            return validated, total_usage
        except LLMConfigurationError:
            raise
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
        except Exception as exc:  # transient API/timeouts/5xx
            last_error = exc

        if attempt == 0:
            sleep_fn(0.5)

    raise LLMInvocationError(
        f"DeepSeek did not return valid {schema.__name__} JSON: {last_error}"
    ) from last_error


def call_text(
    llm: Any,
    messages: List[Dict[str, str]],
    temperature: float = 0.3,
    max_tokens: int = LLM_MAX_TOKENS,
    sleep_fn=time.sleep,
) -> tuple[str, UsageInfo]:
    """Call the LLM for a free-text reply, retrying once on API failures."""

    total_usage = UsageInfo()
    last_error: Optional[Exception] = None

    for attempt in range(2):
        try:
            result = llm.complete(
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=False,
            )
            total_usage.add(result.usage)
            content = (result.content or "").strip()
            if content:
                total_usage.calls = attempt + 1
                return content, total_usage
            last_error = ValueError("empty reply")
        except LLMConfigurationError:
            raise
        except Exception as exc:  # transient API/timeouts/5xx
            last_error = exc

        if attempt == 0:
            sleep_fn(0.5)

    raise LLMInvocationError(f"DeepSeek did not return a reply: {last_error}") from last_error
