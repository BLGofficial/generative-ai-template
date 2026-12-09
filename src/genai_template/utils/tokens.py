"""Cheap token estimates for budgeting/trimming. Not billing-accurate.

For exact Claude counts use the Messages `count_tokens` endpoint; tokenizers differ
per model family, so a local tokenizer would be wrong for at least one provider.
"""

from __future__ import annotations

import json
import math

from genai_template.llm.schemas import CompletionRequest, Message

CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """~4 chars/token heuristic for English text; rounds up."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def estimate_message_tokens(message: Message) -> int:
    total = estimate_tokens(message.content)
    for call in message.tool_calls:
        total += estimate_tokens(call.name) + estimate_tokens(json.dumps(call.arguments))
    for result in message.tool_results:
        total += estimate_tokens(result.content)
    return total


def estimate_request_tokens(request: CompletionRequest) -> int:
    total = estimate_tokens(request.system or "")
    return total + sum(estimate_message_tokens(m) for m in request.messages)
