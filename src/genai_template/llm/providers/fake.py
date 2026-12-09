"""Deterministic offline provider for tests, demos and CI. No network, no keys."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass

from genai_template.llm.providers.base import Provider
from genai_template.llm.schemas import (
    CompletionRequest,
    CompletionResponse,
    StopReason,
    StreamChunk,
    ToolCall,
    Usage,
)
from genai_template.utils.tokens import estimate_request_tokens, estimate_tokens


@dataclass(frozen=True)
class FakeTurn:
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    stop_reason: StopReason | None = None


ScriptItem = str | FakeTurn | BaseException


def _last_user_text(request: CompletionRequest) -> str:
    for msg in reversed(request.messages):
        if msg.role == "user" and msg.content:
            return msg.content
    return ""


def make_fake_provider(
    script: Sequence[ScriptItem] | None = None,
    *,
    name: str = "fake",
    calls: list[CompletionRequest] | None = None,
    delay_s: float = 0.0,
) -> Provider:
    """Build a scripted provider.

    Each call consumes the next script item: a `str` (text reply), a `FakeTurn`
    (text and/or tool calls) or an exception instance (raised). Once the script is
    exhausted, or when none is given, it echoes the last user message.
    `calls`, when given, receives every request for assertions.
    """
    items = list(script or ())
    cursor = [0]

    def next_item(request: CompletionRequest) -> FakeTurn:
        if cursor[0] < len(items):
            item = items[cursor[0]]
            cursor[0] += 1
            if isinstance(item, BaseException):
                raise item
            return FakeTurn(text=item) if isinstance(item, str) else item
        return FakeTurn(text=f"echo: {_last_user_text(request)}")

    async def complete(request: CompletionRequest) -> CompletionResponse:
        if calls is not None:
            calls.append(request)
        if delay_s:
            await asyncio.sleep(delay_s)
        turn = next_item(request)
        stop: StopReason = turn.stop_reason or ("tool_use" if turn.tool_calls else "end_turn")
        return CompletionResponse(
            text=turn.text,
            model=request.model,
            provider=name,
            stop_reason=stop,
            tool_calls=turn.tool_calls,
            usage=Usage(
                input_tokens=estimate_request_tokens(request),
                output_tokens=estimate_tokens(turn.text),
            ),
        )

    async def stream(request: CompletionRequest) -> AsyncIterator[StreamChunk]:
        response = await complete(request)
        words = response.text.split(" ")
        for i, word in enumerate(words):
            yield StreamChunk(text=word if i == len(words) - 1 else f"{word} ")
        yield StreamChunk(response=response)

    return Provider(name=name, complete=complete, stream=stream)
