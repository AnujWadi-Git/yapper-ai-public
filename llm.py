"""LLM access with automatic failover across free providers.

Every provider here speaks the OpenAI-style chat-completions API, so they are
interchangeable. A provider takes part only if its API key is set; they are
tried in this order, and when one is rate-limited, down, or misconfigured the
next is used automatically (with a cooldown so a failing provider isn't hammered):

    custom (LLM_BASE_URL + LLM_API_KEY + LLM_MODEL)  ->  Groq models  ->  Gemini models  ->  OpenRouter

All of Groq, Gemini and OpenRouter have free tiers that need no credit card.
Free-tier limits and model names change often, so every model is overridable.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

import httpx


class LLMRateLimited(RuntimeError):
    """Every available provider is rate-limited (a shared free-tier limit, not the user's own)."""


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_key: str = field(repr=False)  # never printed
    model: str
    extra_headers: dict = field(default_factory=dict)
    extra_body: dict = field(default_factory=dict)  # provider/model-specific request fields


# Tests inject an httpx.MockTransport here; None means a real network client.
_transport: httpx.AsyncBaseTransport | None = None

_down_until: dict[str, float] = {}


def _clean(value: str | None) -> str:
    return (value or "").strip()


def _models(env_name: str, default: str) -> list[str]:
    raw = _clean(os.getenv(env_name)) or default
    return [m.strip() for m in raw.split(",") if m.strip()]


def providers() -> list[Provider]:
    """The configured providers, in priority order."""
    found: list[Provider] = []

    custom_key, custom_url, custom_model = (
        _clean(os.getenv("LLM_API_KEY")),
        _clean(os.getenv("LLM_BASE_URL")).rstrip("/"),
        _clean(os.getenv("LLM_MODEL")),
    )
    if custom_key and custom_url and custom_model:
        found.append(Provider("custom", custom_url, custom_key, custom_model))

    # Free-tier quotas are per MODEL, so each listed model is its own provider entry and
    # the next one takes over when one runs out. (GROQ_MODEL / GEMINI_MODEL accept a
    # comma-separated list.)
    groq_key = _clean(os.getenv("GROQ_API_KEY"))
    if groq_key:
        for model in _models("GROQ_MODEL", "openai/gpt-oss-120b,openai/gpt-oss-20b"):
            found.append(
                Provider(
                    f"groq:{model}",
                    "https://api.groq.com/openai/v1",
                    groq_key,
                    model,
                    # gpt-oss models "think" first and that eats the token budget: keep it short.
                    extra_body={"reasoning_effort": "low"} if model.startswith("openai/gpt-oss") else {},
                )
            )

    gemini_key = _clean(os.getenv("GEMINI_API_KEY"))
    if gemini_key:
        for model in _models("GEMINI_MODEL", "gemini-3.5-flash-lite,gemini-3.1-flash-lite"):
            found.append(
                Provider(
                    f"gemini:{model}",
                    "https://generativelanguage.googleapis.com/v1beta/openai",
                    gemini_key,
                    model,
                )
            )

    openrouter_key = _clean(os.getenv("OPENROUTER_API_KEY"))
    if openrouter_key and openrouter_key != "your_openrouter_api_key_here":
        found.append(
            Provider(
                "openrouter",
                "https://openrouter.ai/api/v1",
                openrouter_key,
                _clean(os.getenv("OPENROUTER_MODEL")) or "openrouter/free",
                {
                    "HTTP-Referer": os.getenv("APP_URL", "http://localhost:8000"),
                    "X-Title": os.getenv("APP_NAME", "Yapper AI"),
                },
            )
        )
    return found


def describe() -> str:
    configured = providers()
    if not configured:
        return "none configured (set GROQ_API_KEY, GEMINI_API_KEY, or OPENROUTER_API_KEY)"
    return ", ".join(f"{p.name}:{p.model}" for p in configured)


def _ordered() -> list[Provider]:
    configured = providers()
    now = time.time()
    available = [p for p in configured if _down_until.get(p.name, 0) <= now]
    # If everything is cooling down, try them all anyway rather than failing instantly.
    return available or configured


def _mark_down(provider: Provider, error: Exception, status: int | None = None) -> None:
    text = str(error).lower()
    if isinstance(error, LLMRateLimited) or status == 429:
        # Daily limits last hours; per-minute limits clear fast.
        seconds = 30 * 60 if ("day" in text or "daily" in text) else 120
    elif status in (401, 403):
        seconds = 15 * 60
    elif status in (400, 404):
        seconds = 10 * 60  # most likely a wrong/retired model name
    else:
        seconds = 30
    _down_until[provider.name] = time.time() + seconds
    print(f"[llm] {provider.name} unavailable for {seconds}s: {type(error).__name__}: {str(error)[:160]}")


def _headers(provider: Provider) -> dict:
    return {
        "Authorization": f"Bearer {provider.api_key}",
        "Content-Type": "application/json",
        **provider.extra_headers,
    }


def _payload(provider: Provider, messages: list[dict], tools: list | None, stream: bool) -> dict:
    payload = {"model": provider.model, "messages": messages, "temperature": 0.3, "max_tokens": 600}
    if tools:
        payload["tools"] = tools
    if stream:
        payload["stream"] = True
    payload.update(provider.extra_body)
    return payload


class _ProviderError(RuntimeError):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


def _raise_for_status(status: int, body: str) -> None:
    if status == 429:
        raise LLMRateLimited(body[:300])
    if status >= 400:
        raise _ProviderError(f"HTTP {status}: {body[:200]}", status)


def _raise_for_error_object(error: object) -> None:
    code = error.get("code") if isinstance(error, dict) else None
    if code == 429:
        raise LLMRateLimited(str(error))
    raise _ProviderError(f"error: {error}")


async def _stream_one(provider: Provider, messages: list[dict], tools: list | None):
    content_parts: list[str] = []
    tool_calls: dict[int, dict] = {}

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=15.0), transport=_transport) as client:
            async with client.stream(
                "POST",
                f"{provider.base_url}/chat/completions",
                headers=_headers(provider),
                json=_payload(provider, messages, tools, stream=True),
            ) as response:
                if response.status_code >= 400:
                    _raise_for_status(response.status_code, (await response.aread()).decode(errors="ignore"))

                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue  # keep-alive comments and blank lines
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue

                    if chunk.get("error"):
                        _raise_for_error_object(chunk["error"])

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    text = delta.get("content")
                    if text:
                        content_parts.append(text)
                        yield ("delta", text)

                    for call in delta.get("tool_calls") or []:
                        entry = tool_calls.setdefault(
                            call.get("index", 0),
                            {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if call.get("id"):
                            entry["id"] = call["id"]
                        function = call.get("function") or {}
                        if function.get("name"):
                            entry["function"]["name"] += function["name"]
                        if function.get("arguments"):
                            entry["function"]["arguments"] += function["arguments"]
    except httpx.TimeoutException as error:
        raise _ProviderError("took too long to answer") from error
    except httpx.RequestError as error:
        raise _ProviderError(f"could not be reached ({type(error).__name__})") from error

    message: dict = {"role": "assistant", "content": "".join(content_parts) or None}
    if tool_calls:
        ordered = [tool_calls[i] for i in sorted(tool_calls)]
        for number, call in enumerate(ordered):
            call["id"] = call["id"] or f"call_{number}"
            call["function"]["arguments"] = call["function"]["arguments"] or "{}"
        message["tool_calls"] = ordered
    yield ("message", message)


async def stream_round(messages: list[dict], tools: list | None):
    """One LLM call, streamed, with failover. Yields ("delta", text) as tokens arrive,
    then ("message", assistant_message). Switching providers is only possible before
    the first token; an error after that is raised to the caller."""
    candidates = _ordered()
    if not candidates:
        raise RuntimeError("No AI provider is configured.")

    last_error: Exception | None = None
    rate_limited_only = True
    for provider in candidates:
        started = False
        try:
            async for item in _stream_one(provider, messages, tools):
                started = True
                yield item
            return
        except (LLMRateLimited, _ProviderError) as error:
            _mark_down(provider, error, getattr(error, "status", None))
            if started:
                raise
            last_error = error
            rate_limited_only = rate_limited_only and isinstance(error, LLMRateLimited)

    if rate_limited_only:
        raise LLMRateLimited(str(last_error))
    raise RuntimeError(f"All AI providers failed: {last_error}")


async def post_round(messages: list[dict], tools: list | None) -> dict:
    """One LLM call (not streamed), with failover. Returns the assistant message."""
    candidates = _ordered()
    if not candidates:
        raise RuntimeError("No AI provider is configured.")

    last_error: Exception | None = None
    rate_limited_only = True
    for provider in candidates:
        try:
            try:
                async with httpx.AsyncClient(timeout=120, transport=_transport) as client:
                    response = await client.post(
                        f"{provider.base_url}/chat/completions",
                        headers=_headers(provider),
                        json=_payload(provider, messages, tools, stream=False),
                    )
            except httpx.TimeoutException as error:
                raise _ProviderError("took too long to answer") from error
            except httpx.RequestError as error:
                raise _ProviderError(f"could not be reached ({type(error).__name__})") from error

            _raise_for_status(response.status_code, response.text)
            data = response.json()
            if data.get("error"):
                _raise_for_error_object(data["error"])
            return data["choices"][0]["message"]
        except (LLMRateLimited, _ProviderError) as error:
            _mark_down(provider, error, getattr(error, "status", None))
            last_error = error
            rate_limited_only = rate_limited_only and isinstance(error, LLMRateLimited)

    if rate_limited_only:
        raise LLMRateLimited(str(last_error))
    raise RuntimeError(f"All AI providers failed: {last_error}")
