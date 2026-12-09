"""Conversation window trimming that never produces an invalid history."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from genai_template.llm.schemas import Message
from genai_template.utils.tokens import estimate_message_tokens


def _units(messages: Sequence[Message]) -> list[list[Message]]:
    """Group a tool-call turn with its results: dropping one without the other is a
    provider 400 (a tool_result must follow its tool_use)."""
    units: list[list[Message]] = []
    for msg in messages:
        if msg.tool_results and units and units[-1][-1].tool_calls:
            units[-1].append(msg)
        else:
            units.append([msg])
    return units


def _starts_clean(unit: list[Message]) -> bool:
    return unit[0].role == "user" and not unit[0].tool_results


def trim_to_budget(
    messages: Sequence[Message],
    max_tokens: int,
    count: Callable[[Message], int] = estimate_message_tokens,
) -> tuple[Message, ...]:
    """Keep the newest messages within `max_tokens`, starting on a plain user turn.

    If even the newest exchange is over budget, return the minimal valid suffix
    (from the last plain user turn) rather than an empty or malformed history.
    """
    units = _units(messages)
    kept: list[list[Message]] = []
    used = 0
    for unit in reversed(units):
        cost = sum(count(m) for m in unit)
        if used + cost > max_tokens:
            break
        kept.insert(0, unit)
        used += cost
    while kept and not _starts_clean(kept[0]):
        kept.pop(0)
    if not kept:
        start = max((i for i, u in enumerate(units) if _starts_clean(u)), default=0)
        kept = units[start:]
    return tuple(m for unit in kept for m in unit)
