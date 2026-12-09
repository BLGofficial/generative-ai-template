"""Embedders: async callables `texts -> vectors`.

`hashing_embedder` is a real lexical model (signed feature hashing of word uni- and
bigrams), not a stub: deterministic, offline, no training. It matches on shared words,
not meaning; switch to a neural embedder for semantic recall.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re
import unicodedata
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

Embedder = Callable[[Sequence[str]], Awaitable[list[list[float]]]]

# Unicode letters/digits, underscore excluded: Cyrillic etc. tokenize, and ASCII text
# splits exactly as before, so existing ASCII-only indexes keep their vectors.
_WORD = re.compile(r"[^\W_]+")


def _hash_vector(text: str, dim: int) -> list[float]:
    # NFKC: decomposed letters (NFD from macOS/PDFs) would otherwise split words.
    words = _WORD.findall(unicodedata.normalize("NFKC", text).lower())
    features = [(w, 1.0) for w in words] + [(f"{a} {b}", 0.5) for a, b in itertools.pairwise(words)]
    vec = [0.0] * dim
    for feature, weight in features:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big")
        vec[h % dim] += weight if (h >> 63) & 1 else -weight  # sign bit cancels collisions
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm else vec


def hashing_embedder(dim: int = 1024) -> Embedder:
    async def embed(texts: Sequence[str]) -> list[list[float]]:
        return [_hash_vector(t, dim) for t in texts]

    return embed


def make_openai_embedder(
    model: str = "text-embedding-3-small", *, client: Any | None = None, batch_size: int = 256
) -> Embedder:
    """OpenAI (or compatible) embeddings; batches requests to stay under input limits."""
    holder: list[Any] = [client]

    async def embed(texts: Sequence[str]) -> list[list[float]]:
        if holder[0] is None:
            import openai

            holder[0] = openai.AsyncOpenAI()
        out: list[list[float]] = []
        for i in range(0, len(texts), batch_size):
            resp = await holder[0].embeddings.create(
                model=model, input=list(texts[i : i + batch_size])
            )
            out.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
        return out

    return embed
