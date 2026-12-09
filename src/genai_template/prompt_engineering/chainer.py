"""Sequential prompt chains: each step's output becomes a variable for later steps."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from genai_template.llm.schemas import CompletionResponse
from genai_template.prompt_engineering.templates import PromptTemplate, render

if TYPE_CHECKING:
    from genai_template.client import LLMClient


@dataclass(frozen=True)
class Step:
    template: PromptTemplate
    output_key: str
    model: str | None = None


@dataclass(frozen=True)
class ChainResult:
    outputs: dict[str, str]
    responses: tuple[CompletionResponse, ...]


async def run_chain(
    client: LLMClient, steps: Sequence[Step], variables: Mapping[str, str]
) -> ChainResult:
    values = dict(variables)
    responses: list[CompletionResponse] = []
    for step in steps:
        # pass only what this template declares; render() rejects unknown variables
        used = {k: v for k, v in values.items() if k in step.template.variables}
        response = await client.complete_prompt(render(step.template, **used), model=step.model)
        values[step.output_key] = response.text
        responses.append(response)
    return ChainResult(values, tuple(responses))
