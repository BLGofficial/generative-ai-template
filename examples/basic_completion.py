"""One completion with retry, fallback, cache and cost tracking applied."""

from __future__ import annotations

import asyncio

from _common import MODEL

from genai_template.client import build_client


async def main() -> None:
    client = build_client()
    response = await client.complete(
        "In one sentence: why do LLM apps need a fallback model?", model=MODEL
    )
    print(response.text)
    route = f"{response.provider}/{response.model}"
    print(f"[{route}] {response.usage} cost=${client.ledger.total_usd:.6f}")


if __name__ == "__main__":
    asyncio.run(main())
