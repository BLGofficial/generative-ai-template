"""Regex + checksum PII detection and redaction.

Checksums (Luhn for cards, mod-97 for IBAN) cut false positives on order numbers
and IDs. Findings store kind and span only, never the matched value, so they are
safe to log.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Literal

PIIKind = Literal["secret", "email", "iban", "credit_card", "ssn", "ipv4", "phone"]


def _luhn_ok(match: str) -> bool:
    digits = [int(c) for c in match if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0


def _iban_ok(match: str) -> bool:
    s = match.replace(" ", "")
    rearranged = s[4:] + s[:4]
    return int("".join(str(int(c, 36)) for c in rearranged)) % 97 == 1


# Order matters: earlier kinds claim their spans first (a card is not also a phone).
_PATTERNS: tuple[tuple[PIIKind, re.Pattern[str], Callable[[str], bool] | None], ...] = (
    (
        "secret",
        re.compile(
            r"\b(?:sk-(?:ant-)?[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{36,}"
            r"|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35})"
        ),
        None,
    ),
    ("email", re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"), None),
    (
        "iban",
        re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b"),
        _iban_ok,
    ),
    ("credit_card", re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)"), _luhn_ok),
    ("ssn", re.compile(r"(?<!\d)(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?!\d)"), None),
    (
        "ipv4",
        re.compile(
            r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?![\d.])"
        ),
        None,
    ),
    (
        "phone",
        re.compile(
            r"(?<![\w+])(?:\+\d{1,3}[\s.-]?\(?\d{1,4}\)?[\s.-]?\d{3,4}[\s.-]?\d{3,4}"
            r"|\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4})(?!\w)"
        ),
        None,
    ),
)

ALL_KINDS: frozenset[PIIKind] = frozenset(k for k, _, _ in _PATTERNS)


@dataclass(frozen=True)
class Finding:
    kind: PIIKind
    start: int
    end: int


@dataclass(frozen=True)
class Redaction:
    text: str
    findings: tuple[Finding, ...]


def find_pii(text: str, kinds: Collection[PIIKind] = ALL_KINDS) -> tuple[Finding, ...]:
    claimed: list[Finding] = []
    for kind, pattern, check in _PATTERNS:
        if kind not in kinds:
            continue
        for m in pattern.finditer(text):
            if check and not check(m.group()):
                continue
            if any(m.start() < f.end and f.start < m.end() for f in claimed):
                continue
            claimed.append(Finding(kind, m.start(), m.end()))
    return tuple(sorted(claimed, key=lambda f: f.start))


def redact(text: str, kinds: Collection[PIIKind] = ALL_KINDS) -> Redaction:
    findings = find_pii(text, kinds)
    out, cursor = [], 0
    for f in findings:
        out.append(text[cursor : f.start])
        out.append(f"[REDACTED_{f.kind.upper()}]")
        cursor = f.end
    out.append(text[cursor:])
    return Redaction("".join(out), findings)


def contains_pii(text: str, kinds: Collection[PIIKind] = ALL_KINDS) -> bool:
    return bool(find_pii(text, kinds))
