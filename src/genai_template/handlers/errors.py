"""Typed exception hierarchy and SDK-exception classification.

Every failure that crosses a module boundary is a `GenAIError`, so callers branch on
type (and `retryable`) instead of string-matching provider messages.
"""

from __future__ import annotations


class GenAIError(Exception):
    """Base for all template errors."""

    retryable: bool = False


class ConfigError(GenAIError):
    """Invalid or missing configuration."""


class TemplateError(GenAIError):
    """Prompt template missing, malformed, or rendered with wrong variables."""


class GuardrailViolation(GenAIError):
    """Input or output blocked by a guardrail policy."""


class OutputValidationError(GenAIError):
    """Model output failed structural validation (JSON / schema / length)."""


class BudgetExceededError(GenAIError):
    """Configured spend ceiling reached; no further calls are made."""


class ToolExecutionError(GenAIError):
    """A tool could not be resolved or executed."""


class RetrievalError(GenAIError):
    """Vector index misuse (dimension mismatch, corrupt index file)."""


class ProviderError(GenAIError):
    """A provider call failed. `retryable` drives retry and fallback decisions."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        retryable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after = retry_after


class RateLimitError(ProviderError):
    def __init__(self, message: str, *, provider: str, retry_after: float | None = None) -> None:
        super().__init__(
            message, provider=provider, status_code=429, retryable=True, retry_after=retry_after
        )


class ProviderTimeoutError(ProviderError):
    def __init__(self, message: str, *, provider: str) -> None:
        super().__init__(message, provider=provider, retryable=True)


class ProviderConnectionError(ProviderError):
    def __init__(self, message: str, *, provider: str) -> None:
        super().__init__(message, provider=provider, retryable=True)


class AuthenticationError(ProviderError):
    def __init__(self, message: str, *, provider: str, status_code: int | None = None) -> None:
        super().__init__(message, provider=provider, status_code=status_code)


class InvalidRequestError(ProviderError):
    def __init__(self, message: str, *, provider: str, status_code: int | None = None) -> None:
        super().__init__(message, provider=provider, status_code=status_code)


class AllProvidersFailedError(GenAIError):
    """Every route in a fallback chain failed; `errors` holds each failure in order."""

    def __init__(self, errors: tuple[GenAIError, ...]) -> None:
        summary = "; ".join(f"{type(e).__name__}: {e}" for e in errors)
        super().__init__(f"all providers failed: {summary}")
        self.errors = errors


_RETRYABLE_STATUS = frozenset({408, 409, 425})


def _retry_after(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    raw = headers.get("retry-after") if headers is not None else None
    try:
        return float(raw) if raw is not None else None
    except ValueError:  # HTTP-date form; let backoff decide
        return None


def from_sdk_exception(exc: BaseException, provider: str) -> ProviderError:
    """Map an Anthropic/OpenAI SDK exception to the template hierarchy.

    Classifies by class name and status code, so neither SDK has to be importable.
    Both SDKs are Stainless-generated and share exception names; `APITimeoutError`
    subclasses `APIConnectionError`, so the timeout check must come first.
    """
    names = {cls.__name__ for cls in type(exc).__mro__}
    msg = str(exc) or type(exc).__name__
    if "APITimeoutError" in names:
        return ProviderTimeoutError(msg, provider=provider)
    if "APIConnectionError" in names:
        return ProviderConnectionError(msg, provider=provider)
    status = getattr(exc, "status_code", None)
    if status == 429:
        return RateLimitError(msg, provider=provider, retry_after=_retry_after(exc))
    if status in (401, 403):
        return AuthenticationError(msg, provider=provider, status_code=status)
    if status is not None and 400 <= status < 500 and status not in _RETRYABLE_STATUS:
        return InvalidRequestError(msg, provider=provider, status_code=status)
    retryable = status is None or status >= 500 or status in _RETRYABLE_STATUS
    return ProviderError(msg, provider=provider, status_code=status, retryable=retryable)
