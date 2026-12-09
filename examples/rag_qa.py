"""Index this repo's README and answer a question with cited sources."""

from __future__ import annotations

import asyncio

from _common import MODEL

from genai_template.client import build_client
from genai_template.pipelines.rag import answer, ingest
from genai_template.retrieval.embeddings import hashing_embedder
from genai_template.retrieval.loaders import load_documents


async def main() -> None:
    embed = hashing_embedder()
    index = await ingest(load_documents(".", patterns=("README.md",)), embed, max_chars=800)
    result = await answer(
        build_client(), index, embed, "How does the fallback chain work?", k=3, model=MODEL
    )
    print(result.text)
    for n, hit in enumerate(result.sources, 1):
        print(f"  [{n}] {hit.chunk.source} #{hit.chunk.index} score={hit.score:.2f}")


if __name__ == "__main__":
    asyncio.run(main())
