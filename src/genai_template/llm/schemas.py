"""Provider-neutral request/response types. Immutable so they hash, cache and share safely."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Role = Literal["user", "assistant"]
Effort = Literal["low", "medium", "high", "xhigh", "max"]
StopReason = Literal["end_turn", "max_tokens", "tool_use", "stop_sequence", "refusal", "other"]

DEFAULT_MAX_TOKENS = 16_000  # keeps non-streaming calls under SDK HTTP timeouts


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class ToolSpec(_Frozen):
    name: str
    description: str
    parameters: dict[str, Any]


class ToolCall(_Frozen):
    id: str
    name: str
    arguments: dict[str, Any]


class ToolResult(_Frozen):
    tool_call_id: str
    content: str
    is_error: bool = False


class Message(_Frozen):
    """One conversation turn.

    `raw` carries the provider-native content (e.g. Anthropic thinking blocks) so an
    assistant turn can be sent back to the same provider byte-for-byte; it is excluded
    from serialization and cache keys.
    """

    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()
    raw: Any = Field(default=None, exclude=True, repr=False)
    raw_provider: str | None = Field(default=None, exclude=True)


class CompletionRequest(_Frozen):
    model: str
    messages: tuple[Message, ...]
    system: str | None = None
    max_tokens: int | None = None
    temperature: float | None = None
    effort: Effort | None = None
    stop: tuple[str, ...] = ()
    tools: tuple[ToolSpec, ...] = ()
    response_schema: dict[str, Any] | None = None
    metadata: dict[str, str] = Field(default_factory=dict)


class Usage(_Frozen):
    """Token usage. `input_tokens` excludes cache reads/writes on every provider."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_read_tokens=self.cache_read_tokens + other.cache_read_tokens,
            cache_write_tokens=self.cache_write_tokens + other.cache_write_tokens,
        )


class CompletionResponse(_Frozen):
    text: str
    model: str
    provider: str
    stop_reason: StopReason
    usage: Usage = Usage()
    tool_calls: tuple[ToolCall, ...] = ()
    latency_ms: float = 0.0
    cached: bool = False
    raw_content: Any = Field(default=None, exclude=True, repr=False)

    def to_message(self) -> Message:
        """Assistant turn to append to history (keeps provider-native blocks)."""
        return Message(
            role="assistant",
            content=self.text,
            tool_calls=self.tool_calls,
            raw=self.raw_content,
            raw_provider=self.provider if self.raw_content is not None else None,
        )


class StreamChunk(_Frozen):
    """A text delta; the last chunk of a stream carries the full `response`."""

    text: str = ""
    response: CompletionResponse | None = None
