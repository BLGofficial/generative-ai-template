"""Real-provider smoke tests. Deselected by default; they cost money.

Run: ANTHROPIC_API_KEY=... uv run pytest -m live
"""

from __future__ import annotations

import os

import pytest
from pydantic import BaseModel

from genai_template.agents.loop import run_agent
from genai_template.client import build_client
from genai_template.config import load_settings
from genai_template.skills import calculator

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.environ.get("ANTHROPIC_API_KEY"), reason="ANTHROPIC_API_KEY unset"),
]


class Capital(BaseModel):
    country: str
    capital: str


@pytest.fixture
def client():  # type: ignore[no-untyped-def]
    return build_client(load_settings())


async def test_complete_and_stream(client) -> None:  # type: ignore[no-untyped-def]
    resp = await client.complete("Reply with exactly the word: pong", model="fast", max_tokens=1000)
    assert "pong" in resp.text.lower() and resp.usage.output_tokens > 0
    chunks = [c async for c in client.stream("Count from 1 to 5.", model="fast", max_tokens=1000)]
    assert chunks[-1].response is not None


async def test_structured_output(client) -> None:  # type: ignore[no-untyped-def]
    out = await client.structured("France: what is its capital?", Capital, model="fast")
    assert out.capital.lower() == "paris"


async def test_tool_round_trip_preserves_raw_blocks(client) -> None:  # type: ignore[no-untyped-def]
    result = await run_agent(client, "Use the calculator to compute 1234*5678.", [calculator])
    assert result.status == "completed" and "7006652" in result.answer.replace(",", "")
