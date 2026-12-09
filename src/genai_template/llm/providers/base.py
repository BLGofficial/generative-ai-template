"""Provider = record of two async callables. Middleware = Provider -> Provider.

Keeping providers as plain data (not class hierarchies) makes every cross-cutting
concern (retry, cache, cost, guardrails, logging) a composable higher-order function.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, replace

from genai_template.llm.schemas import CompletionRequest, CompletionResponse, StreamChunk

Complete = Callable[[CompletionRequest], Awaitable[CompletionResponse]]
Stream = Callable[[CompletionRequest], AsyncIterator[StreamChunk]]


@dataclass(frozen=True, slots=True)
class Provider:
    name: str
    complete: Complete
    stream: Stream

    def with_complete(self, complete: Complete) -> Provider:
        return replace(self, complete=complete)

    def with_stream(self, stream: Stream) -> Provider:
        return replace(self, stream=stream)


Middleware = Callable[[Provider], Provider]


def compose(provider: Provider, *middlewares: Middleware) -> Provider:
    """Wrap `provider`; the first middleware listed is the outermost layer."""
    for mw in reversed(middlewares):
        provider = mw(provider)
    return provider


def stream_from_complete(complete: Complete) -> Stream:
    """Fallback stream for providers without native streaming: one chunk + final."""

    async def stream(request: CompletionRequest) -> AsyncIterator[StreamChunk]:
        response = await complete(request)
        yield StreamChunk(text=response.text)
        yield StreamChunk(response=response)

    return stream
