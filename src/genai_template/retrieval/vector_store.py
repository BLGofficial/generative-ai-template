"""Immutable in-memory vector index with JSON persistence.

Exact cosine scan: fine to ~50k chunks. Beyond that, keep the same `add`/`search`
signatures and back them with pgvector, Qdrant or similar.
"""

from __future__ import annotations

import heapq
import json
import math
import os
import secrets
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from genai_template.handlers.errors import RetrievalError
from genai_template.retrieval.chunking import Chunk


@dataclass(frozen=True)
class Entry:
    chunk: Chunk
    vector: tuple[float, ...]


@dataclass(frozen=True)
class VectorIndex:
    dim: int | None = None
    entries: tuple[Entry, ...] = ()


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


def _unit(v: Sequence[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(x * x for x in v))
    return tuple(x / norm for x in v) if norm else tuple(v)


def add(
    index: VectorIndex, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]
) -> VectorIndex:
    """Return a new index with `chunks` appended (vectors stored L2-normalized)."""
    if len(chunks) != len(vectors):
        raise RetrievalError(f"{len(chunks)} chunks but {len(vectors)} vectors")
    dim = index.dim
    for v in vectors:
        if dim is None:
            dim = len(v)
        if len(v) != dim:
            raise RetrievalError(f"vector dim {len(v)} != index dim {dim}")
    new = tuple(Entry(c, _unit(v)) for c, v in zip(chunks, vectors, strict=True))
    return VectorIndex(dim, index.entries + new)


def search(
    index: VectorIndex, query: Sequence[float], k: int = 4, min_score: float = 0.0
) -> list[Hit]:
    if index.dim is not None and len(query) != index.dim:
        raise RetrievalError(f"query dim {len(query)} != index dim {index.dim}")
    q = _unit(query)
    scored = (
        Hit(e.chunk, sum(a * b for a, b in zip(q, e.vector, strict=True))) for e in index.entries
    )
    return [h for h in heapq.nlargest(k, scored, key=lambda h: h.score) if h.score >= min_score]


def save_index(index: VectorIndex, path: str | Path) -> None:
    data = {
        "dim": index.dim,
        "entries": [{"chunk": asdict(e.chunk), "vector": e.vector} for e in index.entries],
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # Unique temp file in the target's folder: concurrent writers never share one, and
    # the same-filesystem rename stays atomic, so readers see the old or new index whole.
    # open("x") rather than mkstemp: it honors the umask (mkstemp forces 0600).
    tmp = target.with_name(f".{target.name}.{secrets.token_hex(8)}.tmp")
    try:
        with open(tmp, "x", encoding="utf-8") as f:
            json.dump(data, f)
            f.flush()
            os.fsync(f.fileno())  # data on disk before the rename, or power loss can tear it
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def load_index(path: str | Path) -> VectorIndex:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = tuple(Entry(Chunk(**e["chunk"]), tuple(e["vector"])) for e in data["entries"])
        return VectorIndex(data["dim"], entries)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise RetrievalError(f"cannot load index {path}: {exc}") from exc
