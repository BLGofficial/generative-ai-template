"""Tool-calling agent. Offline it runs against a scripted fake model so the full
loop (tool call -> execution -> answer) is visible without an API key."""

from __future__ import annotations

import asyncio

from _common import MODEL, OFFLINE

from genai_template.agents.loop import run_agent
from genai_template.client import build_client
from genai_template.llm.providers.fake import FakeTurn, make_fake_provider
from genai_template.llm.schemas import ToolCall
from genai_template.skills import default_tools

TASK = "A 3-minute track at 128 BPM: how many beats is that? Use the calculator."


async def main() -> None:
    providers = None
    if OFFLINE:  # scripted stand-in for the model's two turns
        call = ToolCall(id="call_1", name="calculator", arguments={"expression": "128*3"})
        script = [FakeTurn(tool_calls=(call,)), "That's 384 beats."]
        providers = {"fake": make_fake_provider(script)}
    client = build_client(providers=providers)
    result = await run_agent(client, TASK, default_tools(), model=MODEL)
    for step in result.steps:
        for call, res in zip(step.response.tool_calls, step.tool_results, strict=True):
            print(f"tool {call.name}({call.arguments}) -> {res.content}")
    print(f"{result.status}: {result.answer}")


if __name__ == "__main__":
    asyncio.run(main())
