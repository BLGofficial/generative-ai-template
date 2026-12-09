"""LLM layer: errors, schemas, fake provider, SDK adapters (pure mapping), router."""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx2 as httpx
import pytest
from anthropic.types import Message as AnthropicMessage

from genai_template.config import Settings
from genai_template.handlers.errors import (
    AuthenticationError,
    ConfigError,
    InvalidRequestError,
    ProviderConnectionError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    from_sdk_exception,
)
from genai_template.llm.providers.anthropic import (
    from_anthropic_message,
    to_anthropic_params,
)
from genai_template.llm.providers.fake import FakeTurn, make_fake_provider
from genai_template.llm.providers.openai import from_openai_completion, to_openai_params
from genai_template.llm.router import infer_provider, resolve_chain
from genai_template.llm.schemas import (
    CompletionRequest,
    Message,
    ToolCall,
    ToolResult,
    ToolSpec,
    Usage,
)

# ---------------------------------------------------------------- errors


def _status_exc(cls: type[Exception], status: int, headers: dict[str, str] | None = None) -> Any:
    req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    resp = httpx.Response(status, request=req, headers=headers or {})
    return cls("boom", response=resp, body=None)  # type: ignore[call-arg]


def test_sdk_rate_limit_maps_to_retryable_with_retry_after() -> None:
    err = from_sdk_exception(
        _status_exc(anthropic.RateLimitError, 429, {"retry-after": "7"}), "anthropic"
    )
    assert isinstance(err, RateLimitError)
    assert err.retryable and err.retry_after == 7.0 and err.provider == "anthropic"


@pytest.mark.parametrize(
    ("cls", "status", "expected", "retryable"),
    [
        (anthropic.AuthenticationError, 401, AuthenticationError, False),
        (anthropic.BadRequestError, 400, InvalidRequestError, False),
        (anthropic.InternalServerError, 529, ProviderError, True),
    ],
)
def test_sdk_status_mapping(
    cls: type[Exception], status: int, expected: type[ProviderError], retryable: bool
) -> None:
    err = from_sdk_exception(_status_exc(cls, status), "anthropic")
    assert type(err) is expected
    assert err.retryable is retryable


def test_sdk_timeout_and_connection_mapping() -> None:
    req = httpx.Request("POST", "https://x")
    assert isinstance(
        from_sdk_exception(anthropic.APITimeoutError(request=req), "a"), ProviderTimeoutError
    )
    conn = anthropic.APIConnectionError(request=req)
    mapped = from_sdk_exception(conn, "a")
    assert isinstance(mapped, ProviderConnectionError) and mapped.retryable


# ---------------------------------------------------------------- schemas


def test_usage_adds() -> None:
    total = Usage(input_tokens=1, output_tokens=2) + Usage(input_tokens=3, cache_read_tokens=4)
    assert (total.input_tokens, total.output_tokens, total.cache_read_tokens) == (4, 2, 4)


def test_raw_is_excluded_from_serialization() -> None:
    msg = Message(role="assistant", content="hi", raw=[object()], raw_provider="anthropic")
    assert "raw" not in json.loads(msg.model_dump_json())


# ---------------------------------------------------------------- fake provider


async def test_fake_echoes_and_records_calls() -> None:
    calls: list[CompletionRequest] = []
    p = make_fake_provider(calls=calls)
    req = CompletionRequest(model="m", messages=(Message(role="user", content="ping"),))
    resp = await p.complete(req)
    assert resp.text == "echo: ping"
    assert resp.stop_reason == "end_turn" and resp.usage.output_tokens > 0
    assert calls == [req]


async def test_fake_script_raises_then_returns_tool_call() -> None:
    call = ToolCall(id="t1", name="calc", arguments={"expr": "1+1"})
    p = make_fake_provider([RateLimitError("slow", provider="fake"), FakeTurn(tool_calls=(call,))])
    req = CompletionRequest(model="m", messages=(Message(role="user", content="x"),))
    with pytest.raises(RateLimitError):
        await p.complete(req)
    resp = await p.complete(req)
    assert resp.stop_reason == "tool_use" and resp.tool_calls == (call,)


async def test_fake_stream_yields_text_then_final_response() -> None:
    p = make_fake_provider(["hello big world"])
    req = CompletionRequest(model="m", messages=(Message(role="user", content="x"),))
    chunks = [c async for c in p.stream(req)]
    assert "".join(c.text for c in chunks) == "hello big world"
    assert chunks[-1].response is not None and chunks[-1].response.text == "hello big world"


# ---------------------------------------------------------------- anthropic adapter


def _tool_req() -> CompletionRequest:
    return CompletionRequest(
        model="claude-opus-5-5",
        system="be terse",
        temperature=0.2,
        effort="high",
        stop=("END",),
        response_schema={"type": "object"},
        tools=(ToolSpec(name="calc", description="math", parameters={"type": "object"}),),
        messages=(
            Message(role="user", content="2+2?"),
            Message(
                role="assistant",
                content="checking",
                tool_calls=(ToolCall(id="tu_1", name="calc", arguments={"expr": "2+2"}),),
            ),
            Message(role="user", tool_results=(ToolResult(tool_call_id="tu_1", content="4"),)),
        ),
    )


def test_to_anthropic_params_maps_everything_and_drops_temperature() -> None:
    p = to_anthropic_params(_tool_req())
    assert "temperature" not in p  # rejected by the current Messages API
    assert p["system"] == "be terse" and p["stop_sequences"] == ["END"]
    assert p["max_tokens"] == 16000  # non-streaming default when unset
    assert p["output_config"] == {
        "effort": "high",
        "format": {"type": "json_schema", "schema": {"type": "object"}},
    }
    assert p["tools"] == [
        {"name": "calc", "description": "math", "input_schema": {"type": "object"}}
    ]
    assistant = p["messages"][1]["content"]
    assert assistant[0] == {"type": "text", "text": "checking"}
    assert assistant[1] == {
        "type": "tool_use",
        "id": "tu_1",
        "name": "calc",
        "input": {"expr": "2+2"},
    }
    assert p["messages"][2]["content"] == [
        {"type": "tool_result", "tool_use_id": "tu_1", "content": "4", "is_error": False}
    ]


def test_to_anthropic_params_round_trips_raw_blocks_unchanged() -> None:
    raw = [{"type": "thinking", "thinking": "", "signature": "sig"}, {"type": "text", "text": "a"}]
    req = CompletionRequest(
        model="claude-opus-5-5",
        messages=(
            Message(role="user", content="q"),
            Message(role="assistant", content="a", raw=raw, raw_provider="anthropic"),
            Message(role="user", content="more"),
        ),
    )
    assert to_anthropic_params(req)["messages"][1]["content"] is raw
    # a custom provider name must still replay its own blocks...
    renamed = req.model_copy(
        update={
            "messages": tuple(m.model_copy(update={"raw_provider": "claude"}) for m in req.messages)
        }
    )
    assert to_anthropic_params(renamed, provider="claude")["messages"][1]["content"] is raw
    # ...but never blocks produced by a different provider instance
    assert to_anthropic_params(renamed)["messages"][1]["content"] == "a"


def test_from_anthropic_message_normalizes() -> None:
    msg = AnthropicMessage.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5-5",
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "content": [
                {"type": "text", "text": "Let me compute."},
                {"type": "tool_use", "id": "tu_9", "name": "calc", "input": {"expr": "3*3"}},
            ],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "cache_read_input_tokens": 100,
                "cache_creation_input_tokens": 0,
            },
        }
    )
    r = from_anthropic_message(msg, latency_ms=12.5)
    assert r.text == "Let me compute." and r.stop_reason == "tool_use"
    assert r.tool_calls == (ToolCall(id="tu_9", name="calc", arguments={"expr": "3*3"}),)
    assert r.usage == Usage(input_tokens=10, output_tokens=5, cache_read_tokens=100)
    assert r.to_message().raw is msg.content and r.to_message().raw_provider == "anthropic"


# ---------------------------------------------------------------- openai adapter


def test_to_openai_params() -> None:
    p = to_openai_params(_tool_req())
    assert p["messages"][0] == {"role": "system", "content": "be terse"}
    assert p["temperature"] == 0.2 and p["stop"] == ["END"]
    assert p["max_completion_tokens"] == 16000 and p["reasoning_effort"] == "high"
    assert p["tools"][0]["function"]["name"] == "calc"
    assistant = p["messages"][2]
    assert assistant["tool_calls"][0]["function"]["arguments"] == '{"expr": "2+2"}'
    assert p["messages"][3] == {"role": "tool", "tool_call_id": "tu_1", "content": "4"}
    assert p["response_format"]["type"] == "json_schema"


def test_from_openai_completion_splits_cached_tokens_and_bad_json() -> None:
    from openai.types.chat import ChatCompletion

    c = ChatCompletion.model_validate(
        {
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-5",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "calc", "arguments": "{not json"},
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": 7,
                "total_tokens": 57,
                "prompt_tokens_details": {"cached_tokens": 20},
            },
        }
    )
    r = from_openai_completion(c, latency_ms=1.0, provider="openai")
    assert r.stop_reason == "tool_use" and r.text == ""
    assert r.usage == Usage(input_tokens=30, output_tokens=7, cache_read_tokens=20)
    assert r.tool_calls[0].arguments == {"__invalid_json__": "{not json"}


# ---------------------------------------------------------------- router


def test_resolve_chain_follows_fallbacks(fake_settings: Settings) -> None:
    chain = resolve_chain(None, fake_settings)
    assert [(r.alias, r.provider, r.model) for r in chain] == [
        ("primary", "fake", "fake-large"),
        ("backup", "fake2", "fake-small"),
    ]
    assert chain[0].params["max_tokens"] == 512


def test_resolve_raw_model_id_infers_provider(fake_settings: Settings) -> None:
    fake_settings.providers["anthropic"] = fake_settings.providers["fake"].model_copy(
        update={"type": "anthropic"}
    )
    (route,) = resolve_chain("claude-haiku-5-5", fake_settings)
    assert route.provider == "anthropic" and route.model == "claude-haiku-5-5"


def test_infer_provider_unknown_raises() -> None:
    assert infer_provider("gpt-5") == "openai"
    with pytest.raises(ConfigError):
        infer_provider("mystery-model")
