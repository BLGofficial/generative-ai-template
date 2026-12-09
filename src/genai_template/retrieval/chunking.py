"""Structure-aware chunking: paragraphs -> sentences -> hard splits, packed greedily."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    source: str
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    source: str
    index: int
    text: str


Unit = tuple[str, bool]  # (text, starts a new paragraph)


def _units(text: str, max_chars: int) -> list[Unit]:
    """Sentences (hard-split if longer than max_chars), tagged with paragraph starts."""
    units: list[Unit] = []
    for para in filter(None, (p.strip() for p in _PARAGRAPH.split(text))):
        first = True
        for sentence in filter(None, (s.strip() for s in _SENTENCE.split(para))):
            for i in range(0, len(sentence), max_chars):
                units.append((sentence[i : i + max_chars], first))
                first = False
    return units


def _join(parts: list[Unit]) -> str:
    """Rebuild text, restoring paragraph breaks between units."""
    out = parts[0][0] if parts else ""
    for text, new_para in parts[1:]:
        out += ("\n\n" if new_para else " ") + text
    return out


def chunk_text(text: str, *, max_chars: int = 1200, overlap: int = 200) -> list[str]:
    """Greedy-pack sentences into chunks <= max_chars. Overlap repeats whole trailing
    sentences (never half-sentences) so context carries across chunk borders."""
    if not 0 <= overlap < max_chars:
        raise ValueError("require 0 <= overlap < max_chars")
    chunks: list[str] = []
    current: list[Unit] = []
    for unit in _units(text, max_chars):
        if current and len(_join([*current, unit])) > max_chars:
            chunks.append(_join(current))
            tail: list[Unit] = []
            for prev in reversed(current):
                candidate = [prev, *tail]
                if len(_join(candidate)) > overlap or len(_join([*candidate, unit])) > max_chars:
                    break
                tail = candidate
            current = tail
        current.append(unit)
    if current:
        chunks.append(_join(current))
    return chunks


def chunk_document(doc: Document, *, max_chars: int = 1200, overlap: int = 200) -> list[Chunk]:
    return [
        Chunk(
            id=hashlib.sha256(f"{doc.id}:{i}:{text}".encode()).hexdigest()[:16],
            doc_id=doc.id,
            source=doc.source,
            index=i,
            text=text,
        )
        for i, text in enumerate(chunk_text(doc.text, max_chars=max_chars, overlap=overlap))
    ]
