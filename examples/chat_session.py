"""Multi-turn chat with an immutable session and token-budgeted context window."""

from __future__ import annotations

import asyncio

from _common import MODEL

from genai_template.client import build_client
from genai_template.pipelines.chat import ChatSession, chat_turn


async def main() -> None:
    client = build_client()
    session = ChatSession(system="You are a concise assistant for a music producer.")
    for line in ("What does a high-pass filter do?", "When would I use one on vocals?"):
        session, response = await chat_turn(client, session, line, model=MODEL)
        print(f"you> {line}\nai>  {response.text}\n")
    print(f"turns kept: {len(session.messages)}, spend: ${client.ledger.total_usd:.6f}")


if __name__ == "__main__":
    asyncio.run(main())
