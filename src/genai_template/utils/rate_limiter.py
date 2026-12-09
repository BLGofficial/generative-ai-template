"""Async token-bucket rate limiter (per provider) and its middleware."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable

from genai_template.llm.providers.base import Middleware, Provider
from genai_template.llm.schemas import CompletionRequest, CompletionResponse, StreamChunk


class TokenBucket:
    """`rate_per_s` sustained, `burst` peak. Fair under concurrency via a lock."""

    def __init__(
        self,
        rate_per_s: float,
        burst: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._rate, self._burst, self._clock, self._sleep = rate_per_s, float(burst), clock, sleep
        self._tokens = float(burst)
        self._last = clock()
        # serializes refill+consume; without it concurrent waiters over-draw the bucket
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        now = self._clock()
        self._tokens = min(self._burst, self._tokens + (now - self._last) * self._rate)
        self._last = now

    async def acquire(self) -> None:
        async with self._lock:
            self._refill()
            if self._tokens < 1:
                await self._sleep((1 - self._tokens) / self._rate)
                self._refill()
            self._tokens -= 1


def with_rate_limit(bucket: TokenBucket) -> Middleware:
    def middleware(provider: Provider) -> Provider:
        async def complete(request: CompletionRequest) -> CompletionResponse:
            await bucket.acquire()
            return await provider.complete(request)

        async def stream(request: CompletionRequest) -> AsyncIterator[StreamChunk]:
            await bucket.acquire()
            async for chunk in provider.stream(request):
                yield chunk

        return Provider(name=provider.name, complete=complete, stream=stream)

    return middleware
