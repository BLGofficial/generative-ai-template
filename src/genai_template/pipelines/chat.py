"""Multi-turn chat with an immutable session and token-budgeted context."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from genai_template.llm.schemas import CompletionResponse, Message
from genai_template.memory.short_term import trim_to_budget

if TYPE_CHECKING:
    from genai_template.client import LLMClient


@dataclass(frozen=True)
class ChatSession:
    messages: tuple[Message, ...] = ()
    system: str | None = None


async def chat_turn(
    client: LLMClient,
    session: ChatSession,
    user_input: str,
    *,
    model: str | None = None,
    max_context_tokens: int = 100_000,
    **kw: Any,
) -> tuple[ChatSession, CompletionResponse]:
    """Send one user turn; return the extended session and the response.

    The full history stays in the session; only the window sent is trimmed.
    """
    history = (*session.messages, Message(role="user", content=user_input))
    window = trim_to_budget(history, max_context_tokens)
    response = await client.complete(window, model=model, system=session.system, **kw)
    return replace(session, messages=(*history, response.to_message())), response
