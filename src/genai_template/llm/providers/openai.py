"""OpenAI Chat Completions adapter (openai>=3.60).

Chat Completions (not Responses) is used on purpose: the same adapter then serves
any OpenAI-compatible server (vLLM, Ollama, LM Studio, OpenRouter) via `base_url`.
"""

from __future__ import annotations

import json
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

PROVIDER = "openai"

_FINISH: dict[str, StopReason] = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "refusal",
}
# OpenAI reasoning_effort has no xhigh/max; clamp to its top level.
_EFFORT = {"low": "low", "medium": "medium", "high": "high", "xhigh": "high", "max": "high"}


def _message_params(msg: Message) -> list[dict[str, Any]]:
    if msg.role == "assistant":
        out: dict[str, Any] = {"role": "assistant", "content": msg.content or None}
        if msg.tool_calls:
            out["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                }
                for c in msg.tool_calls
            ]
        return [out]
    params: list[dict[str, Any]] = [
        {"role": "tool", "tool_call_id": r.tool_call_id, "content": r.content}
        for r in msg.tool_results
    ]
    if msg.content or not msg.tool_results:
        params.append({"role": "user", "content": msg.content})
    return params


def to_openai_params(
    request: CompletionRequest, *, max_tokens_param: str = "max_completion_tokens"
) -> dict[str, Any]:
    """Translate a neutral request into `chat.completions.create` kwargs."""
    messages: list[dict[str, Any]] = []
    if request.system:
        messages.append({"role": "system", "content": request.system})
    for m in request.messages:
        messages.extend(_message_params(m))
    params: dict[str, Any] = {
        "model": request.model,
        "messages": messages,
        max_tokens_param: request.max_tokens or DEFAULT_MAX_TOKENS,
    }
    if request.temperature is not None:
        params["temperature"] = request.temperature
    if request.stop:
        params["stop"] = list(request.stop)
    if request.effort:
        params["reasoning_effort"] = _EFFORT[request.effort]
    if request.tools:
        params["tools"] = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in request.tools
        ]
    if request.response_schema is not None:
        # strict=False: arbitrary pydantic schemas rarely meet strict-mode rules;
        # the client validates the parsed output itself.
        params["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "response", "schema": request.response_schema, "strict": False},
        }
    return params


def _parse_arguments(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw or "{}")
    except json.JSONDecodeError:
        return {"__invalid_json__": raw}
    return parsed if isinstance(parsed, dict) else {"__invalid_json__": raw}


def _usage(u: Any) -> Usage:
    if u is None:
        return Usage()
    details = getattr(u, "prompt_tokens_details", None)
    cached = (getattr(details, "cached_tokens", None) or 0) if details else 0
    # prompt_tokens includes cached tokens; normalize to Anthropic semantics (uncached only)
    return Usage(
        input_tokens=u.prompt_tokens - cached,
        output_tokens=u.completion_tokens,
        cache_read_tokens=cached,
    )


def from_openai_completion(
    completion: Any, *, latency_ms: float, provider: str
) -> CompletionResponse:
    choice = completion.choices[0]
    msg = choice.message
    calls = tuple(
        ToolCall(id=c.id, name=c.function.name, arguments=_parse_arguments(c.function.arguments))
        for c in (msg.tool_calls or ())
        if c.type == "function"
    )
    return CompletionResponse(
        text=msg.content or "",
        model=completion.model,
        provider=provider,
        stop_reason=_FINISH.get(choice.finish_reason or "", "other"),
        tool_calls=calls,
        usage=_usage(completion.usage),
        latency_ms=latency_ms,
    )


def make_openai_provider(
    *,
    client: Any | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    timeout_s: float = 600.0,
    max_tokens_param: str = "max_completion_tokens",
    name: str = PROVIDER,
) -> Provider:
    """Build the provider; SDK client created lazily, SDK retries disabled."""
    holder: list[Any] = [client]

    def sdk() -> Any:
        if holder[0] is None:
            try:
                import openai
            except ImportError as exc:  # pragma: no cover - depends on extras
                raise ConfigError(
                    "install the extra: pip install 'genai-template[openai]'"
                ) from exc
            holder[0] = openai.AsyncOpenAI(
                api_key=api_key, base_url=base_url, timeout=timeout_s, max_retries=0
            )
        return holder[0]

    def wrap(exc: Exception) -> Exception:
        return from_sdk_exception(exc, name) if type(exc).__module__.startswith("openai") else exc

    async def complete(request: CompletionRequest) -> CompletionResponse:
        params = to_openai_params(request, max_tokens_param=max_tokens_param)
        started = time.perf_counter()
        try:
            completion = await sdk().chat.completions.create(**params)
        except Exception as exc:
            raise wrap(exc) from exc
        return from_openai_completion(
            completion, latency_ms=(time.perf_counter() - started) * 1000, provider=name
        )

    async def stream(request: CompletionRequest) -> AsyncIterator[StreamChunk]:
        params = to_openai_params(request, max_tokens_param=max_tokens_param)
        params |= {"stream": True, "stream_options": {"include_usage": True}}
        started = time.perf_counter()
        text: list[str] = []
        calls: dict[int, dict[str, str]] = {}  # tool-call deltas arrive split by index
        finish, model, usage = "", request.model, Usage()
        try:
            async for chunk in await sdk().chat.completions.create(**params):
                model = chunk.model or model
                if chunk.usage is not None:
                    usage = _usage(chunk.usage)
                for choice in chunk.choices:
                    finish = choice.finish_reason or finish
                    delta = choice.delta
                    if delta.content:
                        text.append(delta.content)
                        yield StreamChunk(text=delta.content)
                    for tc in delta.tool_calls or ():
                        slot = calls.setdefault(tc.index, {"id": "", "name": "", "args": ""})
                        slot["id"] = tc.id or slot["id"]
                        if tc.function is not None:
                            slot["name"] = tc.function.name or slot["name"]
                            slot["args"] += tc.function.arguments or ""
        except Exception as exc:
            raise wrap(exc) from exc
        yield StreamChunk(
            response=CompletionResponse(
                text="".join(text),
                model=model,
                provider=name,
                stop_reason=_FINISH.get(finish, "other"),
                tool_calls=tuple(
                    ToolCall(id=c["id"], name=c["name"], arguments=_parse_arguments(c["args"]))
                    for _, c in sorted(calls.items())
                ),
                usage=usage,
                latency_ms=(time.perf_counter() - started) * 1000,
            )
        )

    return Provider(name=name, complete=complete, stream=stream)
