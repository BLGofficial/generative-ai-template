"""Long-term memory: facts stored in a vector index, recalled by similarity."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace

from genai_template.retrieval.chunking import Chunk
from genai_template.retrieval.embeddings import Embedder
from genai_template.retrieval.vector_store import VectorIndex, add, search


@dataclass(frozen=True)
class LongTermMemory:
    embedder: Embedder
    index: VectorIndex = field(default_factory=VectorIndex)


async def remember(memory: LongTermMemory, text: str, *, source: str = "memory") -> LongTermMemory:
    """Return a new memory with `text` stored. Exact duplicates are ignored."""
    chunk_id = hashlib.sha256(text.encode()).hexdigest()[:16]
    if any(e.chunk.id == chunk_id for e in memory.index.entries):
        return memory
    chunk = Chunk(id=chunk_id, doc_id=chunk_id, source=source, index=0, text=text)
    (vector,) = await memory.embedder([text])
    return replace(memory, index=add(memory.index, [chunk], [vector]))


async def recall(
    memory: LongTermMemory, query: str, *, k: int = 3, min_score: float = 0.1
) -> list[str]:
    if not memory.index.entries:
        return []
    (vector,) = await memory.embedder([query])
    return [h.chunk.text for h in search(memory.index, vector, k=k, min_score=min_score)]
