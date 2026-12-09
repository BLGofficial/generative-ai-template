"""Guardrail middleware: input PII redaction + injection tripwire, output limits/redaction."""

from __future__ import annotations

from collections.abc import AsyncIterator

from genai_template.config import GuardrailsConfig
from genai_template.guardrails.injection import score_injection
from genai_template.guardrails.pii import redact
from genai_template.handlers.errors import GuardrailViolation, OutputValidationError
from genai_template.llm.providers.base import Middleware, Provider
from genai_template.llm.schemas import (
    CompletionRequest,
    CompletionResponse,
    Message,
    StreamChunk,
)


def _guard_message(msg: Message, cfg: GuardrailsConfig) -> Message:
    if msg.role != "user":  # assistant turns are the model's own output
        return msg
    texts = [msg.content, *(r.content for r in msg.tool_results)]
    if cfg.injection_block_threshold is not None:
        for text in texts:
            result = score_injection(text)
            if result.score >= cfg.injection_block_threshold:
                raise GuardrailViolation(f"possible prompt injection: {', '.join(result.signals)}")
    if not cfg.redact_input_pii:
        return msg
    return msg.model_copy(
        update={
            "content": redact(msg.content).text,
            "tool_results": tuple(
                r.model_copy(update={"content": redact(r.content).text}) for r in msg.tool_results
            ),
        }
    )


def guard_request(request: CompletionRequest, cfg: GuardrailsConfig) -> CompletionRequest:
    messages = tuple(_guard_message(m, cfg) for m in request.messages)
    return request.model_copy(update={"messages": messages})


def guard_response(response: CompletionResponse, cfg: GuardrailsConfig) -> CompletionResponse:
    if cfg.max_output_chars is not None and len(response.text) > cfg.max_output_chars:
        raise OutputValidationError(
            f"output {len(response.text)} chars exceeds limit {cfg.max_output_chars}"
        )
    if cfg.redact_output_pii:
        return response.model_copy(update={"text": redact(response.text).text})
    return response


def with_guardrails(cfg: GuardrailsConfig) -> Middleware:
    """When output redaction is on, streams are buffered: PII can straddle chunks."""

    def middleware(provider: Provider) -> Provider:
        async def complete(request: CompletionRequest) -> CompletionResponse:
            return guard_response(await provider.complete(guard_request(request, cfg)), cfg)

        async def stream(request: CompletionRequest) -> AsyncIterator[StreamChunk]:
            guarded = guard_request(request, cfg)
            buffer_output = cfg.redact_output_pii or cfg.max_output_chars is not None
            async for chunk in provider.stream(guarded):
                if chunk.response is not None:
                    final = guard_response(chunk.response, cfg)
                    if buffer_output:
                        yield StreamChunk(text=final.text)
                    yield StreamChunk(response=final)
                elif not buffer_output:
                    yield chunk

        return Provider(name=provider.name, complete=complete, stream=stream)

    return middleware
