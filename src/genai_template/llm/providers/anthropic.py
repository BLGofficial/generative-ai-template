"""Anthropic Messages API adapter (anthropic>=2.18).

Mapping functions are pure and unit-tested without network; only
`make_anthropic_provider` touches the SDK.

API notes (Dec 2026):
- `temperature`/`top_p`/`top_k` are rejected by the current API, so they are never sent.
- Assistant turns produced by this adapter are replayed with their original content
  blocks (`Message.raw`) so thinking blocks survive the preserved-thinking check.
- Server-side refusal fallbacks (`fallbacks="default"`) are enabled for models that
  support them; disable with `server_fallbacks: false` in config.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any

from genai_template.handlers.errors import ConfigError, from_sdk_exception
from genai_template.llm.providers.base import Provider
from genai_template.llm.schemas import (
    DEFAULT_MAX_TOKENS,
    CompletionRequest,
    CompletionResponse,
    Message,
    StopReason,
    StreamChunk,
    ToolCall,
    Usage,
)

PROVIDER = "anthropic"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Models that accept `fallbacks="default"`; others (e.g. Haiku 5.5) have no server-side fallback.
SERVER_FALLBACK_MODELS = frozenset(
    {
        "claude-fable-5-2",
        "claude-fable-5-1",
        "claude-opus-5-5",
        "claude-opus-5",
        "claude-sonnet-5-5",
    }
)

_STOP_REASONS: dict[str, StopReason] = {
    "end_turn": "end_turn",
    "max_tokens": "max_tokens",
    "model_context_window_exceeded": "max_tokens",
    "tool_use": "tool_use",
    "stop_sequence": "stop_sequence",
    "refusal": "refusal",
}


def _message_param(msg: Message, provider: str) -> dict[str, Any]:
    # replay only blocks this provider instance produced (thinking blocks are account-bound)
    if msg.role == "assistant" and msg.raw is not None and msg.raw_provider == provider:
        return {"role": "assistant", "content": msg.raw}
    if msg.role == "assistant" and msg.tool_calls:
        blocks: list[dict[str, Any]] = (
            [{"type": "text", "text": msg.content}] if msg.content else []
        )
        blocks += [
            {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
            for c in msg.tool_calls
        ]
        return {"role": "assistant", "content": blocks}
    if msg.tool_results:
        # tool_result blocks must precede any text in the same user turn
        blocks = [
            {
                "type": "tool_result",
                "tool_use_id": r.tool_call_id,
                "content": r.content,
                "is_error": r.is_error,
            }
            for r in msg.tool_results
        ]
        if msg.content:
            blocks.append({"type": "text", "text": msg.content})
        return {"role": "user", "content": blocks}
    return {"role": msg.role, "content": msg.content}


def to_anthropic_params(request: CompletionRequest, *, provider: str = PROVIDER) -> dict[str, Any]:
    """Translate a neutral request into `messages.create` keyword arguments.
    `provider` is the configured provider name whose raw blocks may be replayed."""
    params: dict[str, Any] = {
        "model": request.model,
        "max_tokens": request.max_tokens or DEFAULT_MAX_TOKENS,
        "messages": [_message_param(m, provider) for m in request.messages],
    }
    if request.system:
        params["system"] = request.system
    if request.stop:
        params["stop_sequences"] = list(request.stop)
    if request.tools:
        params["tools"] = [
            {"name": t.name, "description": t.description, "input_schema": t.parameters}
            for t in request.tools
        ]
    output_config: dict[str, Any] = {}
    if request.effort:
        output_config["effort"] = request.effort
    if request.response_schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": request.response_schema}
    if output_config:
        params["output_config"] = output_config
    return params


def from_anthropic_message(
    message: Any, *, latency_ms: float, provider: str = PROVIDER
) -> CompletionResponse:
    """Normalize an SDK `Message`/`BetaMessage` into a `CompletionResponse`."""
    text = "".join(b.text for b in message.content if b.type == "text")
    calls = tuple(
        ToolCall(id=b.id, name=b.name, arguments=dict(b.input))
        for b in message.content
        if b.type == "tool_use"
    )
    u = message.usage
    return CompletionResponse(
        text=text,
        model=message.model,
        provider=provider,
        stop_reason=_STOP_REASONS.get(message.stop_reason or "", "other"),
        tool_calls=calls,
        usage=Usage(
            input_tokens=u.input_tokens,
            output_tokens=u.output_tokens,
            cache_read_tokens=u.cache_read_input_tokens or 0,
            cache_write_tokens=u.cache_creation_input_tokens or 0,
        ),
        latency_ms=latency_ms,
        raw_content=message.content,
    )


def make_anthropic_provider(
    *,
    client: Any | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout_s: float = 600.0,
    server_fallbacks: bool = True,
    name: str = PROVIDER,
) -> Provider:
    """Build the provider. The SDK client is created lazily on first call.

    SDK-internal retries are disabled (`max_retries=0`): the template's retry
    middleware is the single retry policy, otherwise attempts multiply.
    Without `api_key` the SDK resolves ANTHROPIC_API_KEY or an `ant auth login` profile.
    """
    holder: list[Any] = [client]

    def sdk() -> Any:
        if holder[0] is None:
            try:
                import anthropic
            except ImportError as exc:  # pragma: no cover - depends on extras
                raise ConfigError(
                    "install the extra: pip install 'genai-template[anthropic]'"
                ) from exc
            holder[0] = anthropic.AsyncAnthropic(
                api_key=api_key, base_url=base_url, timeout=timeout_s, max_retries=0
            )
        return holder[0]

    def call_args(request: CompletionRequest) -> tuple[Any, dict[str, Any]]:
        params = to_anthropic_params(request, provider=name)
        if not server_fallbacks:
            return sdk().messages, params
        if request.model in SERVER_FALLBACK_MODELS:
            params |= {"betas": [FALLBACK_BETA], "fallbacks": "default"}
        return sdk().beta.messages, params

    async def complete(request: CompletionRequest) -> CompletionResponse:
        api, params = call_args(request)
        started = time.perf_counter()
        try:
            message = await api.create(**params)
        except Exception as exc:
            if type(exc).__module__.startswith("anthropic"):
                raise from_sdk_exception(exc, name) from exc
            raise
        return from_anthropic_message(
            message, latency_ms=(time.perf_counter() - started) * 1000, provider=name
        )

    async def stream(request: CompletionRequest) -> AsyncIterator[StreamChunk]:
        api, params = call_args(request)
        started = time.perf_counter()
        try:
            async with api.stream(**params) as s:
                async for text in s.text_stream:
                    yield StreamChunk(text=text)
                final = await s.get_final_message()
        except Exception as exc:
            if type(exc).__module__.startswith("anthropic"):
                raise from_sdk_exception(exc, name) from exc
            raise
        yield StreamChunk(
            response=from_anthropic_message(
                final, latency_ms=(time.perf_counter() - started) * 1000, provider=name
            )
        )

    return Provider(name=name, complete=complete, stream=stream)
