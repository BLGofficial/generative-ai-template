"""Planner/executor: decompose a goal into steps, run each as an agent, synthesize."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pydantic import BaseModel, Field

from genai_template.agents.loop import AgentResult, run_agent
from genai_template.agents.tools import Tool

if TYPE_CHECKING:
    from genai_template.client import LLMClient

PLANNER_SYSTEM = (
    "You break a goal into the fewest concrete, independently checkable steps. "
    "Each step must be doable with the listed tools or plain reasoning. "
    "Return only the JSON plan."
)


class PlanStep(BaseModel):
    id: int
    instruction: str


class Plan(BaseModel):
    goal: str
    steps: list[PlanStep] = Field(min_length=1)


@dataclass(frozen=True)
class PlanResult:
    plan: Plan
    step_results: tuple[AgentResult, ...]
    answer: str


async def make_plan(
    client: LLMClient,
    goal: str,
    tools: Sequence[Tool],
    *,
    model: str | None = None,
    max_steps: int = 6,
) -> Plan:
    tool_list = "\n".join(f"- {t.name}: {t.description}" for t in tools) or "- (none)"
    prompt = f"Goal: {goal}\n\nTools:\n{tool_list}\n\nUse at most {max_steps} steps."
    plan = await client.structured(prompt, Plan, model=model, system=PLANNER_SYSTEM)
    return plan.model_copy(update={"steps": plan.steps[:max_steps]})


async def run_plan(
    client: LLMClient,
    plan: Plan,
    tools: Sequence[Tool],
    *,
    model: str | None = None,
    max_steps_per_task: int = 6,
) -> PlanResult:
    """Run steps sequentially; each sees prior results so later steps can build on them."""
    results: list[AgentResult] = []
    for step in plan.steps:
        done = "\n".join(
            f"Step {s.id} result: {r.answer}" for s, r in zip(plan.steps, results, strict=False)
        )
        task = (
            f"Overall goal: {plan.goal}\n"
            f"{done or 'No steps completed yet.'}\n\n"
            f"Do step {step.id} only: {step.instruction}"
        )
        results.append(
            await run_agent(client, task, tools, model=model, max_steps=max_steps_per_task)
        )
    findings = "\n".join(
        f"{s.id}. {s.instruction} -> {r.answer}" for s, r in zip(plan.steps, results, strict=True)
    )
    final = await client.complete(
        f"Goal: {plan.goal}\n\nStep results:\n{findings}\n\nWrite the final answer.", model=model
    )
    return PlanResult(plan, tuple(results), final.text)
