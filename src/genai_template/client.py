"""`LLMClient`: the one entry point apps use. Thin shell over the functional core.

Per-provider middleware stack (outermost first):
    logging -> guardrails -> cost/budget -> cache -> rate limit -> retry -> SDK
Cache sits outside the rate limiter so hits don't consume quota, and inside cost so
hits are never billed. Fallback across routes happens above the stack.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from genai_template.config import ProviderConfig, Settings, load_settings
from genai_template.fallback.retry import (
    RetryPolicy,
    Sleep,
    complete_with_fallback,
    stream_with_fallback,
    with_retry,
)
from genai_template.guardrails.middleware import with_guardrails
from genai_template.guardrails.validators import parse_structured, strict_json_schema
from genai_template.handlers.errors import ConfigError, OutputValidationError
from genai_template.llm.providers.base import Middleware, Provider, compose
from genai_template.llm.providers.fake import make_fake_provider
from genai_template.llm.router import resolve_chain
from genai_template.llm.schemas import (
    CompletionRequest,
    CompletionResponse,
    Effort,
    Message,
    StreamChunk,
    ToolSpec,
)
from genai_template.prompt_engineering.templates import RenderedPrompt
from genai_template.utils.cache import TTLCache, with_cache
from genai_template.utils.cost import Ledger, with_cost_tracking
from genai_template.utils.logging import LOGGER_NAME, with_logging
from genai_template.utils.rate_limiter import TokenBucket, with_rate_limit

Prompt = str | Sequence[Message]


def _messages(prompt: Prompt) -> tuple[Message, ...]:
    return (Message(role="user", content=prompt),) if isinstance(prompt, str) else tuple(prompt)


@dataclass(frozen=True)
class LLMClient:
    settings: Settings
    providers: Mapping[str, Provider]
    ledger: Ledger

    def _attempts(
        self,
        prompt: Prompt,
        model: str | None,
        *,
        system: str | None = None,
        tools: Sequence[ToolSpec] = (),
        max_tokens: int | None = None,
        temperature: float | None = None,
        effort: Effort | None = None,
        stop: Sequence[str] = (),
        response_schema: dict[str, Any] | None = None,
        metadata: Mapping[str, str] | None = None,
    ) -> list[tuple[Provider, CompletionRequest]]:
        messages = _messages(prompt)
        attempts = []
        for route in resolve_chain(model, self.settings):
            if route.provider not in self.providers:
                raise ConfigError(
                    f"route {route.alias!r} needs unknown provider {route.provider!r}"
                )
            request = CompletionRequest(
                model=route.model,
                messages=messages,
                system=system,
                max_tokens=max_tokens if max_tokens is not None else route.params.get("max_tokens"),
                temperature=temperature
                if temperature is not None
                else route.params.get("temperature"),
                effort=effort or route.params.get("effort"),
                stop=tuple(stop),
                tools=tuple(tools),
                response_schema=response_schema,
                metadata=dict(metadata or {}),
            )
            attempts.append((self.providers[route.provider], request))
        return attempts

    async def complete(
        self, prompt: Prompt, *, model: str | None = None, **kw: Any
    ) -> CompletionResponse:
        """One completion, with retry, fallback, cache, budget and guardrails applied."""
        return await complete_with_fallback(self._attempts(prompt, model, **kw))

    async def stream(
        self, prompt: Prompt, *, model: str | None = None, **kw: Any
    ) -> AsyncIterator[StreamChunk]:
        """Text deltas; the final chunk carries the full `CompletionResponse`."""
        async for chunk in stream_with_fallback(self._attempts(prompt, model, **kw)):
            yield chunk

    async def complete_prompt(
        self, rendered: RenderedPrompt, *, model: str | None = None, **kw: Any
    ) -> CompletionResponse:
        """Complete a rendered template; its `name@version` is logged with the call."""
        metadata = {**kw.pop("metadata", {}), "prompt": rendered.prompt_id}
        return await self.complete(
            rendered.user, model=model, system=rendered.system, metadata=metadata, **kw
        )

    async def structured[T: BaseModel](
        self,
        prompt: Prompt,
        schema: type[T],
        *,
        model: str | None = None,
        repair_attempts: int = 1,
        **kw: Any,
    ) -> T:
        """Schema-constrained output, validated locally; feeds validation errors back
        to the model up to `repair_attempts` times (covers providers without native
        structured output)."""
        messages = list(_messages(prompt))
        json_schema = strict_json_schema(schema)
        for attempt in range(repair_attempts + 1):
            response = await self.complete(messages, model=model, response_schema=json_schema, **kw)
            try:
                return parse_structured(response.text, schema)
            except OutputValidationError as exc:
                if attempt == repair_attempts:
                    raise
                messages += [
                    response.to_message(),
                    Message(
                        role="user",
                        content=f"Your JSON did not validate:\n{exc}\nReturn corrected JSON only.",
                    ),
                ]
        raise AssertionError("unreachable")  # pragma: no cover


def build_provider(name: str, cfg: ProviderConfig, env: Mapping[str, str] = os.environ) -> Provider:
    # Blank = unset, as the SDKs treat their own env vars: an explicit api_key="" would
    # stop them from falling back to other credentials (e.g. an `ant auth login` profile).
    api_key = (env.get(cfg.api_key_env, "").strip() or None) if cfg.api_key_env else None
    if cfg.type == "fake":
        return make_fake_provider(name=name)
    if cfg.type == "anthropic":
        from genai_template.llm.providers.anthropic import make_anthropic_provider

        return make_anthropic_provider(
            api_key=api_key,
            base_url=cfg.base_url,
            timeout_s=cfg.timeout_s,
            server_fallbacks=cfg.server_fallbacks,
            name=name,
        )
    from genai_template.llm.providers.openai import make_openai_provider

    if api_key is None and cfg.base_url and not cfg.api_key_env:
        api_key = "not-needed"  # local OpenAI-compatible servers ignore it; the SDK requires one
    return make_openai_provider(
        api_key=api_key,
        base_url=cfg.base_url,
        timeout_s=cfg.timeout_s,
        max_tokens_param=cfg.max_tokens_param,
        name=name,
    )


def build_client(
    settings: Settings | None = None,
    *,
    providers: Mapping[str, Provider] | None = None,
    env: Mapping[str, str] = os.environ,
    sleep: Sleep = asyncio.sleep,
) -> LLMClient:
    """Wire settings into a client. `providers` overrides raw providers by name (tests)."""
    settings = settings or load_settings(env=env)
    rt = settings.runtime
    ledger = Ledger(max_usd=rt.budget_usd)
    pricing = {m.model: m.pricing for m in settings.models.values() if m.pricing}
    cache: TTLCache[CompletionResponse] = TTLCache(rt.cache.ttl_s, rt.cache.max_entries)
    logger = logging.getLogger(f"{LOGGER_NAME}.llm")
    overrides = providers or {}

    wrapped: dict[str, Provider] = {}
    for name, cfg in settings.providers.items():
        raw = overrides.get(name) or build_provider(name, cfg, env)
        limit = rt.rate_limit_for(name)
        stack: list[Middleware] = [
            with_logging(logger, log_content=rt.log_content),
            with_guardrails(rt.guardrails),
            with_cost_tracking(ledger, pricing.get),
        ]
        if rt.cache.enabled:
            stack.append(with_cache(cache))
        stack += [
            with_rate_limit(TokenBucket(limit.requests_per_s, limit.burst)),
            with_retry(
                RetryPolicy(rt.retry.max_attempts, rt.retry.base_delay_s, rt.retry.max_delay_s),
                sleep=sleep,
            ),
        ]
        wrapped[name] = compose(raw, *stack)
    return LLMClient(settings=settings, providers=wrapped, ledger=ledger)
