"""Tool decorator/execution, agent loop, planner, built-in skills."""

from __future__ import annotations

import asyncio
from typing import Annotated

import pytest
from pydantic import Field

from genai_template.agents.loop import run_agent
from genai_template.agents.planner import Plan, PlanStep, make_plan, run_plan
from genai_template.agents.tools import execute_tool_call, tool
from genai_template.client import build_client
from genai_template.config import Settings
from genai_template.llm.providers.fake import FakeTurn, make_fake_provider
from genai_template.llm.schemas import CompletionRequest, ToolCall
from genai_template.skills.calculator import calculate, calculator


@tool
def add(a: int, b: Annotated[int, Field(description="second addend")] = 1) -> int:
    """Add two integers."""
    return a + b


@tool(name="slow", timeout_s=0.01)
async def slow_tool() -> str:
    """Sleeps too long."""
    await asyncio.sleep(1)
    return "late"


def test_tool_schema_from_signature() -> None:
    assert add.name == "add" and add.description == "Add two integers."
    schema = add.spec.parameters
    assert schema["required"] == ["a"] and schema["additionalProperties"] is False
    assert schema["properties"]["b"]["description"] == "second addend"


async def test_execute_tool_call_paths() -> None:
    tools = {"add": add, "slow": slow_tool}
    ok = await execute_tool_call(tools, ToolCall(id="1", name="add", arguments={"a": 2, "b": 3}))
    assert (ok.content, ok.is_error) == ("5", False)
    bad = await execute_tool_call(tools, ToolCall(id="2", name="add", arguments={"a": "x"}))
    assert bad.is_error and "a" in bad.content
    missing = await execute_tool_call(tools, ToolCall(id="3", name="nope", arguments={}))
    assert missing.is_error and "available: add, slow" in missing.content
    timed = await execute_tool_call(tools, ToolCall(id="4", name="slow", arguments={}))
    assert timed.is_error and "timed out" in timed.content
    junk = await execute_tool_call(
        tools, ToolCall(id="5", name="add", arguments={"__invalid_json__": "{"})
    )
    assert junk.is_error and "valid JSON" in junk.content


async def test_agent_runs_parallel_tools_then_answers(fake_settings: Settings) -> None:
    calls: list[CompletionRequest] = []
    script = [
        FakeTurn(
            tool_calls=(
                ToolCall(id="c1", name="calculator", arguments={"expression": "6*7"}),
                ToolCall(id="c2", name="add", arguments={"a": 1, "b": 2}),
            )
        ),
        "6*7 is 42 and 1+2 is 3.",
    ]
    client = build_client(
        fake_settings, providers={"fake": make_fake_provider(script, calls=calls)}
    )
    result = await run_agent(client, "compute", [calculator, add])
    assert (result.status, result.answer) == ("completed", "6*7 is 42 and 1+2 is 3.")
    assert len(result.steps) == 1
    tool_turn = calls[1].messages[-1]  # all results in ONE user message
    assert [(r.tool_call_id, r.content) for r in tool_turn.tool_results] == [
        ("c1", "42"),
        ("c2", "3"),
    ]
    assert {t.name for t in calls[0].tools} == {"calculator", "add"}


async def test_agent_stops_at_max_steps_and_respects_approval(fake_settings: Settings) -> None:
    loop_turn = FakeTurn(tool_calls=(ToolCall(id="x", name="add", arguments={"a": 1}),))
    client = build_client(
        fake_settings,
        providers={"fake": make_fake_provider([loop_turn] * 5), "fake2": make_fake_provider()},
    )

    async def deny(_: ToolCall) -> bool:
        return False

    result = await run_agent(client, "loop", [add], max_steps=2, approve=deny)
    assert result.status == "max_steps"
    assert all(r.is_error and "declined" in r.content for s in result.steps for r in s.tool_results)


async def test_planner_makes_and_runs_plan(fake_settings: Settings) -> None:
    plan_json = (
        '{"goal": "g", "steps": [{"id": 1, "instruction": "find"},'
        ' {"id": 2, "instruction": "sum"}]}'
    )
    script = [plan_json, "found 3", "sum is 5", "Final: 5"]
    client = build_client(fake_settings, providers={"fake": make_fake_provider(script)})
    plan = await make_plan(client, "g", [add])
    assert plan == Plan(
        goal="g", steps=[PlanStep(id=1, instruction="find"), PlanStep(id=2, instruction="sum")]
    )
    result = await run_plan(client, plan, [add])
    assert [r.answer for r in result.step_results] == ["found 3", "sum is 5"]
    assert result.answer == "Final: 5"


@pytest.mark.parametrize(
    ("expr", "expected"),
    [("2*(3+4)**2", "98"), ("sqrt(16) + pi*0", "4.0"), ("10/4", "2.5"), ("-3 % 2", "1")],
)
def test_calculator(expr: str, expected: str) -> None:
    assert calculate(expr) == expected


@pytest.mark.parametrize(
    "expr", ["__import__('os').system('id')", "9**999999", "a + 1", "(lambda: 1)()", "1/0"]
)
def test_calculator_rejects_unsafe_or_invalid(expr: str) -> None:
    with pytest.raises(ValueError):
        calculate(expr)
