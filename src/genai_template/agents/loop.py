"""Tool-calling agent loop (provider-neutral, manual loop for approval hooks + logging)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from genai_template.agents.tools import Tool, execute_tool_call
from genai_template.llm.schemas import CompletionResponse, Message, ToolCall, ToolResult, Usage

if TYPE_CHECKING:
    from genai_template.client import LLMClient, Prompt

AgentStatus = Literal["completed", "max_steps", "max_tokens", "refusal"]
Approve = Callable[[ToolCall], Awaitable[bool]]
_TERMINAL: dict[str, AgentStatus] = {"max_tokens": "max_tokens", "refusal": "refusal"}


@dataclass(frozen=True)
class AgentStep:
    response: CompletionResponse
    tool_results: tuple[ToolResult, ...]


@dataclass(frozen=True)
class AgentResult:
    answer: str
    status: AgentStatus
    steps: tuple[AgentStep, ...]
    messages: tuple[Message, ...]
    usage: Usage


async def run_agent(
    client: LLMClient,
    task: Prompt,
    tools: Sequence[Tool],
    *,
    model: str | None = None,
    system: str | None = None,
    max_steps: int = 8,
    max_tokens: int | None = None,
    approve: Approve | None = None,
) -> AgentResult:
    """Loop: model -> tool calls (run concurrently) -> results -> model, until it answers.

    `approve` is a human-in-the-loop gate: return False to decline a call; the model
    sees a "declined" result and can adapt. History is append-only, which keeps
    provider-side thinking blocks valid across turns.
    """
    registry = {t.name: t for t in tools}
    specs = [t.spec for t in tools]
    messages: list[Message] = (
        [Message(role="user", content=task)] if isinstance(task, str) else list(task)
    )
    steps: list[AgentStep] = []
    usage = Usage()

    async def run_one(call: ToolCall) -> ToolResult:
        if approve is not None and not await approve(call):
            return ToolResult(
                tool_call_id=call.id, content="user declined this call", is_error=True
            )
        return await execute_tool_call(registry, call)

    def result(answer: str, status: AgentStatus) -> AgentResult:
        return AgentResult(answer, status, tuple(steps), tuple(messages), usage)

    for _ in range(max_steps):
        response = await client.complete(
            messages, model=model, system=system, tools=specs, max_tokens=max_tokens
        )
        usage = usage + response.usage
        messages.append(response.to_message())
        # Never run tools from a truncated or refused turn: inputs may be incomplete.
        if response.stop_reason != "tool_use" or not response.tool_calls:
            return result(response.text, _TERMINAL.get(response.stop_reason, "completed"))
        tool_results = tuple(await asyncio.gather(*map(run_one, response.tool_calls)))
        # All results go back in ONE user turn; splitting them discourages parallel calls.
        messages.append(Message(role="user", tool_results=tool_results))
        steps.append(AgentStep(response, tool_results))
    return result(steps[-1].response.text if steps else "", "max_steps")
