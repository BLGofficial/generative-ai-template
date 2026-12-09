"""Structured JSON logging, PII-redacting filter, and the call-logging middleware."""

from __future__ import annotations

import json
import logging
import logging.config
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import yaml

from genai_template.guardrails.pii import redact
from genai_template.llm.providers.base import Middleware, Provider
from genai_template.llm.schemas import CompletionRequest, CompletionResponse, StreamChunk

LOGGER_NAME = "genai_template"


class JsonFormatter(logging.Formatter):
    """One JSON object per line; structured fields come from `extra={"event": {...}}`."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        event = getattr(record, "event", None)
        if isinstance(event, dict):
            payload.update(event)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class RedactingFilter(logging.Filter):
    """Last line of defense: scrub PII from messages before any handler sees them."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = redact(record.getMessage()).text
        record.args = None
        return True


def configure_logging(path: str | Path | None = None, level: str = "INFO") -> None:
    if path and Path(path).is_file():
        logging.config.dictConfig(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    handler.addFilter(RedactingFilter())
    root = logging.getLogger(LOGGER_NAME)
    root.handlers[:] = [handler]
    root.setLevel(level)


def _event(
    request: CompletionRequest, response: CompletionResponse, log_content: bool
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "event": "llm.call",
        "provider": response.provider,
        "model": request.model,
        "prompt": request.metadata.get("prompt"),
        "stop_reason": response.stop_reason,
        "latency_ms": round(response.latency_ms, 1),
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "cache_read_tokens": response.usage.cache_read_tokens,
        "cached": response.cached,
    }
    if log_content:  # opt-in only: prompts/outputs may hold user data
        event["output"] = redact(response.text).text
    return event


def with_logging(logger: logging.Logger, *, log_content: bool = False) -> Middleware:
    def middleware(provider: Provider) -> Provider:
        def fail(request: CompletionRequest, exc: Exception, started: float) -> None:
            logger.warning(
                "llm call failed",
                extra={
                    "event": {
                        "event": "llm.error",
                        "provider": provider.name,
                        "model": request.model,
                        "error": type(exc).__name__,
                        "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                    }
                },
            )

        async def complete(request: CompletionRequest) -> CompletionResponse:
            started = time.perf_counter()
            try:
                response = await provider.complete(request)
            except Exception as exc:
                fail(request, exc, started)
                raise
            logger.info("llm call", extra={"event": _event(request, response, log_content)})
            return response

        async def stream(request: CompletionRequest) -> AsyncIterator[StreamChunk]:
            started = time.perf_counter()
            try:
                async for chunk in provider.stream(request):
                    if chunk.response is not None:
                        event = _event(request, chunk.response, log_content)
                        logger.info("llm stream", extra={"event": event | {"stream": True}})
                    yield chunk
            except Exception as exc:
                fail(request, exc, started)
                raise

        return Provider(name=provider.name, complete=complete, stream=stream)

    return middleware
