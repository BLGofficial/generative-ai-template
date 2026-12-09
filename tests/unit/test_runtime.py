"""Middleware + utils: retry, cache (single-flight), rate limiter, cost ledger, tokens."""

from __future__ import annotations

import asyncio

import pytest

from genai_template.config import Pricing
from genai_template.fallback.retry import RetryPolicy, backoff_delay, with_retry
from genai_template.handlers.errors import (
    BudgetExceededError,
    InvalidRequestError,
    RateLimitError,
)
from genai_template.llm.providers.base import compose
from genai_template.llm.providers.fake import FakeTurn, make_fake_provider
from genai_template.llm.schemas import CompletionRequest, Message, Usage
from genai_template.utils.cache import TTLCache, request_cache_key, with_cache
from genai_template.utils.cost import Ledger, cost_usd, with_cost_tracking
from genai_template.utils.rate_limiter import TokenBucket
from genai_template.utils.tokens import estimate_request_tokens, estimate_tokens


def _req(text: str = "hi", model: str = "m") -> CompletionRequest:
    return CompletionRequest(model=model, messages=(Message(role="user", content=text),))


# ---------------------------------------------------------------- retry


def test_backoff_is_exponential_capped_and_honours_retry_after() -> None:
    p = RetryPolicy(max_attempts=5, base_delay_s=1.0, max_delay_s=5.0, jitter=False)
    assert [backoff_delay(p, n) for n in (1, 2, 3, 4)] == [1.0, 2.0, 4.0, 5.0]
    assert backoff_delay(p, 1, retry_after=3.0) == 3.0


async def test_retry_recovers_from_retryable_error() -> None:
    sleeps: list[float] = []

    async def fake_sleep(s: float) -> None:
        sleeps.append(s)

    base = make_fake_provider([RateLimitError("429", provider="f", retry_after=2.0), "ok"])
    p = with_retry(RetryPolicy(max_attempts=3, jitter=False), sleep=fake_sleep)(base)
    assert (await p.complete(_req())).text == "ok"
    assert sleeps == [2.0]


async def test_retry_does_not_retry_non_retryable() -> None:
    calls: list[CompletionRequest] = []
    base = make_fake_provider([InvalidRequestError("bad", provider="f"), "ok"], calls=calls)
    p = with_retry(RetryPolicy(max_attempts=3, base_delay_s=0))(base)
    with pytest.raises(InvalidRequestError):
        await p.complete(_req())
    assert len(calls) == 1


# ---------------------------------------------------------------- cache


def test_cache_key_ignores_metadata_but_not_content() -> None:
    a = _req("x").model_copy(update={"metadata": {"trace": "1"}})
    b = _req("x").model_copy(update={"metadata": {"trace": "2"}})
    assert request_cache_key(a) == request_cache_key(b) != request_cache_key(_req("y"))


async def test_cache_hit_is_marked_and_skips_provider() -> None:
    calls: list[CompletionRequest] = []
    p = with_cache(TTLCache(ttl_s=60, max_entries=10))(make_fake_provider(calls=calls))
    first, second = await p.complete(_req()), await p.complete(_req())
    assert (first.cached, second.cached) == (False, True)
    assert second.text == first.text and len(calls) == 1


async def test_cache_does_not_store_truncated_responses() -> None:
    calls: list[CompletionRequest] = []
    base = make_fake_provider(
        [FakeTurn(text="cut", stop_reason="max_tokens"), FakeTurn(text="full")], calls=calls
    )
    p = with_cache(TTLCache(ttl_s=60, max_entries=10))(base)
    await p.complete(_req())
    assert (await p.complete(_req())).text == "full"
    assert len(calls) == 2


async def test_cache_single_flight_dedupes_concurrent_misses() -> None:
    calls: list[CompletionRequest] = []
    p = with_cache(TTLCache(ttl_s=60, max_entries=10))(
        make_fake_provider(calls=calls, delay_s=0.01)
    )
    results = await asyncio.gather(*(p.complete(_req()) for _ in range(5)))
    assert len(calls) == 1 and {r.text for r in results} == {"echo: hi"}


def test_ttl_cache_expires_and_evicts_lru() -> None:
    now = [0.0]
    c: TTLCache[str] = TTLCache(ttl_s=10, max_entries=2, clock=lambda: now[0])
    c.set("a", "1")
    c.set("b", "2")
    c.get("a")  # touch a -> b becomes LRU
    c.set("c", "3")
    assert (c.get("a"), c.get("b"), c.get("c")) == ("1", None, "3")
    now[0] = 11
    assert c.get("a") is None


# ---------------------------------------------------------------- rate limiter


async def test_token_bucket_waits_when_empty() -> None:
    now = [0.0]
    slept: list[float] = []

    async def sleep(s: float) -> None:
        slept.append(s)
        now[0] += s

    bucket = TokenBucket(rate_per_s=2.0, burst=1, clock=lambda: now[0], sleep=sleep)
    await bucket.acquire()
    await bucket.acquire()
    assert slept == [pytest.approx(0.5)]


# ---------------------------------------------------------------- cost / tokens


def test_cost_usd_includes_cache_rates() -> None:
    price = Pricing(
        input_per_mtok=4.0, output_per_mtok=20.0, cache_read_per_mtok=0.2, cache_write_per_mtok=5.0
    )
    usage = Usage(
        input_tokens=1_000_000,
        output_tokens=500_000,
        cache_read_tokens=1_000_000,
        cache_write_tokens=0,
    )
    assert cost_usd(usage, price) == pytest.approx(4.0 + 10.0 + 0.2)


async def test_ledger_tracks_spend_and_enforces_budget() -> None:
    price = Pricing(input_per_mtok=1_000_000.0, output_per_mtok=0.0)  # $1 per input token
    ledger = Ledger(max_usd=2.5)
    p = with_cost_tracking(ledger, lambda _model: price)(make_fake_provider())
    await p.complete(_req("one"))  # fake usage: input tokens = estimate("one") = 1
    assert ledger.total_usd == pytest.approx(1.0)
    assert ledger.by_model["m"].calls == 1
    await p.complete(_req("two"))
    ledger.record("m", Usage(input_tokens=1), price)
    with pytest.raises(BudgetExceededError):
        await p.complete(_req("three"))


def test_token_estimates() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd" * 10) == 10
    req = CompletionRequest(
        model="m", system="abcd", messages=(Message(role="user", content="abcdabcd"),)
    )
    assert estimate_request_tokens(req) == 3


async def test_compose_applies_first_middleware_outermost() -> None:
    order: list[str] = []

    def tag(name: str):  # type: ignore[no-untyped-def]
        def mw(p):  # type: ignore[no-untyped-def]
            async def complete(req):  # type: ignore[no-untyped-def]
                order.append(name)
                return await p.complete(req)

            return p.with_complete(complete)

        return mw

    await compose(make_fake_provider(), tag("outer"), tag("inner")).complete(_req())
    assert order == ["outer", "inner"]
