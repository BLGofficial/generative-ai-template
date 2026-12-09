"""LLMClient end-to-end over fake providers: routing, fallback, cost, structured, stream."""

from __future__ import annotations

import importlib
from typing import Any

import pytest
from pydantic import BaseModel

from genai_template.client import build_client, build_provider
from genai_template.config import ProviderConfig, Settings
from genai_template.handlers.errors import (
    AllProvidersFailedError,
    BudgetExceededError,
    InvalidRequestError,
    ProviderConnectionError,
    RateLimitError,
)
from genai_template.llm.providers.fake import make_fake_provider
from genai_template.llm.schemas import CompletionRequest
from genai_template.prompt_engineering.chainer import Step, run_chain
from genai_template.prompt_engineering.templates import PromptTemplate


async def test_complete_uses_default_route_and_params(fake_settings: Settings) -> None:
    calls: list[CompletionRequest] = []
    client = build_client(fake_settings, providers={"fake": make_fake_provider(calls=calls)})
    resp = await client.complete("hello", system="sys")
    assert resp.text == "echo: hello" and resp.model == "fake-large"
    assert calls[0].max_tokens == 512 and calls[0].system == "sys"
    assert client.ledger.by_model["fake-large"].calls == 1


async def test_falls_back_after_retries_exhausted(fake_settings: Settings) -> None:
    down = ProviderConnectionError("down", provider="fake")
    client = build_client(
        fake_settings,
        providers={
            "fake": make_fake_provider([down, down]),
            "fake2": make_fake_provider(["ok"], name="fake2"),
        },
    )
    resp = await client.complete("hi")
    assert (resp.text, resp.model, resp.provider) == ("ok", "fake-small", "fake2")


async def test_all_routes_failing_raises_with_each_error(fake_settings: Settings) -> None:
    client = build_client(
        fake_settings,
        providers={
            "fake": make_fake_provider([InvalidRequestError("bad", provider="fake")]),
            "fake2": make_fake_provider([RateLimitError("slow", provider="fake2")] * 2),
        },
    )
    with pytest.raises(AllProvidersFailedError) as info:
        await client.complete("hi")
    assert [type(e) for e in info.value.errors] == [InvalidRequestError, RateLimitError]


async def test_cache_hit_is_not_billed(fake_settings: Settings) -> None:
    client = build_client(fake_settings)
    await client.complete("same")
    second = await client.complete("same")
    assert second.cached and client.ledger.by_model["fake-large"].calls == 1


async def test_budget_blocks_calls(fake_settings: Settings) -> None:
    settings = fake_settings.model_copy(
        update={"runtime": fake_settings.runtime.model_copy(update={"budget_usd": 1e-9})}
    )
    client = build_client(settings)
    await client.complete("first")
    with pytest.raises(BudgetExceededError):
        await client.complete("second")


class Verdict(BaseModel):
    label: str
    confidence: float


async def test_structured_repairs_once(fake_settings: Settings) -> None:
    calls: list[CompletionRequest] = []
    script = ['{"label": "spam"}', '{"label": "spam", "confidence": 0.9}']
    client = build_client(
        fake_settings, providers={"fake": make_fake_provider(script, calls=calls)}
    )
    out = await client.structured("classify: WIN A PRIZE", Verdict)
    assert out == Verdict(label="spam", confidence=0.9)
    schema = calls[0].response_schema
    assert schema is not None and schema["additionalProperties"] is False
    assert set(schema["required"]) == {"label", "confidence"}
    assert "confidence" in calls[1].messages[-1].content  # error fed back to the model


async def test_stream_yields_text_and_records_cost(fake_settings: Settings) -> None:
    client = build_client(fake_settings, providers={"fake": make_fake_provider(["a b c"])})
    chunks = [c async for c in client.stream("go")]
    assert "".join(c.text for c in chunks) == "a b c"
    assert chunks[-1].response is not None
    assert client.ledger.by_model["fake-large"].calls == 1


async def test_template_and_chain_track_prompt_version(fake_settings: Settings) -> None:
    calls: list[CompletionRequest] = []
    client = build_client(
        fake_settings, providers={"fake": make_fake_provider(["OUTLINE", "ESSAY"], calls=calls)}
    )
    outline = PromptTemplate(name="outline", version=2, template="Outline: {{topic}}")
    essay = PromptTemplate(name="essay", version=1, template="Write from: {{outline}}")
    result = await run_chain(
        client,
        [Step(outline, output_key="outline"), Step(essay, output_key="essay")],
        {"topic": "tides"},
    )
    assert result.outputs == {"topic": "tides", "outline": "OUTLINE", "essay": "ESSAY"}
    assert calls[1].messages[0].content == "Write from: OUTLINE"
    assert [c.metadata["prompt"] for c in calls] == ["outline@2", "essay@1"]


@pytest.mark.parametrize(
    ("cfg", "module", "factory", "env"),
    [
        (
            ProviderConfig(type="anthropic", api_key_env="ANTHROPIC_API_KEY"),
            "genai_template.llm.providers.anthropic",
            "make_anthropic_provider",
            {"ANTHROPIC_API_KEY": ""},
        ),
        (
            ProviderConfig(type="openai", api_key_env="OPENAI_API_KEY"),
            "genai_template.llm.providers.openai",
            "make_openai_provider",
            {"OPENAI_API_KEY": "   "},
        ),
    ],
)
def test_blank_api_key_env_is_treated_as_unset(
    monkeypatch: pytest.MonkeyPatch,
    cfg: ProviderConfig,
    module: str,
    factory: str,
    env: dict[str, str],
) -> None:
    # A blank line in a sourced .env must not reach the SDK as api_key="": an explicit
    # key stops the SDK from reading its own env vars and `ant auth login` profiles.
    seen: dict[str, Any] = {}
    monkeypatch.setattr(
        importlib.import_module(module), factory, lambda **kw: seen.update(kw) or "provider"
    )
    build_provider("p", cfg, env)
    assert seen["api_key"] is None
