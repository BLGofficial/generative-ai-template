"""Few-shot example formatting and selection."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from genai_template.llm.schemas import Message


@dataclass(frozen=True)
class Example:
    input: str
    output: str


def few_shot_messages(examples: Sequence[Example], k: int | None = None) -> tuple[Message, ...]:
    """Examples as alternating user/assistant turns (stronger signal than inline text)."""
    chosen = examples if k is None else examples[:k]
    return tuple(
        msg
        for ex in chosen
        for msg in (
            Message(role="user", content=ex.input),
            Message(role="assistant", content=ex.output),
        )
    )


def _words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"\w+", text.lower()))


def jaccard(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / len(wa | wb) if wa | wb else 0.0


def select_examples(
    query: str,
    examples: Sequence[Example],
    k: int,
    similarity: Callable[[str, str], float] = jaccard,
) -> list[Example]:
    """Top-k examples most similar to `query` (stable for ties)."""
    ranked = sorted(enumerate(examples), key=lambda p: (-similarity(query, p[1].input), p[0]))
    return [ex for _, ex in ranked[:k]]
