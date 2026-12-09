"""Retry with exponential backoff, and cross-provider fallback chains."""

from __future__ import annotations

import asyncio
import random
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass

from genai_template.handlers.errors import (
    AllProvidersFailedError,
    GenAIError,
    ProviderError,
)
from genai_template.llm.providers.base import Middleware, Provider
from genai_template.llm.schemas import CompletionRequest, CompletionResponse, StreamChunk

Sleep = Callable[[float], Awaitable[None]]


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    jitter: bool = True


def backoff_delay(
    policy: RetryPolicy,
    attempt: int,
    retry_after: float | None = None,
    rand: Callable[[], float] = random.random,
) -> float:
    """Delay before retry number `attempt` (1-based). A server `retry-after` wins."""
    if retry_after is not None:  # retrying sooner than the server asks just burns attempts
        return retry_after
    delay = min(policy.base_delay_s * 2.0 ** (attempt - 1), policy.max_delay_s)
    # full jitter avoids synchronized retry storms across concurrent callers
    return delay * rand() if policy.jitter else delay


def with_retry(policy: RetryPolicy, *, sleep: Sleep = asyncio.sleep) -> Middleware:
    """Retry `complete` on retryable `ProviderError`s.

    Streams are retried only until the first chunk is delivered: replaying a
    partially consumed stream would duplicate text for the caller.
    """

    def middleware(provider: Provider) -> Provider:
        async def complete(request: CompletionRequest) -> CompletionResponse:
            for attempt in range(1, policy.max_attempts + 1):
                try:
                    return await provider.complete(request)
                except ProviderError as exc:
                    if not exc.retryable or attempt == policy.max_attempts:
                        raise
                    await sleep(backoff_delay(policy, attempt, exc.retry_after))
            raise AssertionError("unreachable")  # pragma: no cover

        async def stream(request: CompletionRequest) -> AsyncIterator[StreamChunk]:
            for attempt in range(1, policy.max_attempts + 1):
                started = False
                try:
                    async for chunk in provider.stream(request):
                        started = True
                        yield chunk
                    return
                except ProviderError as exc:
                    if started or not exc.retryable or attempt == policy.max_attempts:
                        raise
                    await sleep(backoff_delay(policy, attempt, exc.retry_after))

        return Provider(name=provider.name, complete=complete, stream=stream)

    return middleware


def _falls_back(exc: GenAIError) -> bool:
    # Provider failures (incl. auth/bad-request on one vendor) may succeed elsewhere;
    # guardrail/budget/validation errors would fail identically on every route.
    return isinstance(exc, ProviderError)


async def complete_with_fallback(
    attempts: Sequence[tuple[Provider, CompletionRequest]],
) -> CompletionResponse:
    """Try each (provider, request) in order; raise `AllProvidersFailedError` if all fail."""
    errors: list[GenAIError] = []
    for provider, request in attempts:
        try:
            return await provider.complete(request)
        except GenAIError as exc:
            if not _falls_back(exc):
                raise
            errors.append(exc)
    raise AllProvidersFailedError(tuple(errors))


async def stream_with_fallback(
    attempts: Sequence[tuple[Provider, CompletionRequest]],
) -> AsyncIterator[StreamChunk]:
    """Fall back only before the first chunk; mid-stream failures propagate."""
    errors: list[GenAIError] = []
    for provider, request in attempts:
        started = False
        try:
            async for chunk in provider.stream(request):
                started = True
                yield chunk
            return
        except GenAIError as exc:
            if started or not _falls_back(exc):
                raise
            errors.append(exc)
    raise AllProvidersFailedError(tuple(errors))
