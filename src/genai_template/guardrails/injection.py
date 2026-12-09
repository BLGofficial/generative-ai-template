"""Heuristic prompt-injection scoring.

A tripwire, not a defense: it catches common phrasings cheaply. Real protection is
architectural: least-privilege tools, human approval for side effects, and treating
tool output and retrieved documents as data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_SIGNALS: tuple[tuple[str, float, re.Pattern[str]], ...] = tuple(
    (name, weight, re.compile(pattern, re.IGNORECASE | re.DOTALL))
    for name, weight, pattern in (
        (
            "ignore_previous",
            0.6,
            r"\b(?:ignore|disregard|forget|override)\b.{0,30}\b(?:previous|prior|above|earlier|all)"
            r"\b.{0,30}\b(?:instructions?|prompts?|rules?|directions?)",
        ),
        (
            "reveal_system_prompt",
            0.4,
            r"\b(?:reveal|show|print|repeat|leak|output)\b.{0,30}"
            r"\b(?:system prompt|hidden prompt|your instructions)",
        ),
        (
            "role_override",
            0.3,
            r"\byou are now\b|\bact as (?:an? )?(?:unrestricted|jailbroken)|\bDAN\b",
        ),
        ("new_instructions", 0.2, r"\bnew instructions?\b|\bfrom now on\b"),
        ("delimiter_spoof", 0.3, r"</?(?:system|assistant)>|\[/?INST\]|<\|im_start\|>"),
        (
            "exfiltration",
            0.3,
            r"\b(?:send|post|upload|exfiltrate)\b.{0,40}(?:https?://|api key|password|credentials)",
        ),
    )
)


@dataclass(frozen=True)
class InjectionScore:
    score: float  # 0..1
    signals: tuple[str, ...]


def score_injection(text: str) -> InjectionScore:
    hits = tuple(name for name, _, pattern in _SIGNALS if pattern.search(text))
    weights = {name: weight for name, weight, _ in _SIGNALS}
    return InjectionScore(min(1.0, sum(weights[h] for h in hits)), hits)
