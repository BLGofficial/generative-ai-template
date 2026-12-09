"""Response cache: TTL + LRU, keyed by a hash of the request, with single-flight."""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections import OrderedDict
from collections.abc import Callable

from genai_template.llm.providers.base import Middleware, Provider
from genai_template.llm.schemas import CompletionRequest, CompletionResponse

# Truncated, refused or errored answers must not be replayed from cache.
CACHEABLE_STOPS = frozenset({"end_turn", "tool_use", "stop_sequence"})


class TTLCache[V]:
    """In-process TTL+LRU map. Swap for Redis etc. by matching get/set."""

    def __init__(
        self, ttl_s: float, max_entries: int, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._ttl, self._max, self._clock = ttl_s, max_entries, clock
        self._data: OrderedDict[str, tuple[float, V]] = OrderedDict()

    def get(self, key: str) -> V | None:
        hit = self._data.get(key)
        if hit is None:
            return None
        expires, value = hit
        if self._clock() >= expires:
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return value

    def set(self, key: str, value: V) -> None:
        self._data[key] = (self._clock() + self._ttl, value)
        self._data.move_to_end(key)
        while len(self._data) > self._max:
            self._data.popitem(last=False)


def request_cache_key(request: CompletionRequest) -> str:
    """Stable key over everything that shapes the answer (metadata excluded)."""
    payload = request.model_dump_json(exclude={"metadata"})
    return hashlib.sha256(payload.encode()).hexdigest()


def with_cache(cache: TTLCache[CompletionResponse]) -> Middleware:
    """Cache `complete`. Concurrent identical misses share one in-flight call.

    Streams bypass the cache: a replayed stream would hide latency characteristics
    callers rely on. Opt out per request with metadata {"cache": "off"}.
    """
    inflight: dict[str, asyncio.Future[CompletionResponse]] = {}

    def middleware(provider: Provider) -> Provider:
        async def complete(request: CompletionRequest) -> CompletionResponse:
            if request.metadata.get("cache") == "off":
                return await provider.complete(request)
            key = request_cache_key(request)
            hit = cache.get(key)
            if hit is not None:
                return hit.model_copy(update={"cached": True})
            if key in inflight:
                return (await asyncio.shield(inflight[key])).model_copy(update={"cached": True})
            future: asyncio.Future[CompletionResponse] = asyncio.get_running_loop().create_future()
            inflight[key] = future
            try:
                response = await provider.complete(request)
            except asyncio.CancelledError:
                future.cancel()
                raise
            except Exception as exc:
                future.set_exception(exc)
                future.exception()  # mark retrieved: no "never retrieved" warning without waiters
                raise
            finally:
                inflight.pop(key, None)
            future.set_result(response)
            if response.stop_reason in CACHEABLE_STOPS:
                cache.set(key, response)
            return response

        return provider.with_complete(complete)

    return middleware
