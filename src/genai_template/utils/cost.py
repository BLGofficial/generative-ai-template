"""Cost accounting and budget enforcement."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

from genai_template.config import Pricing
from genai_template.handlers.errors import BudgetExceededError
from genai_template.llm.providers.base import Middleware, Provider
from genai_template.llm.schemas import CompletionRequest, CompletionResponse, StreamChunk, Usage

PricingLookup = Callable[[str], Pricing | None]


def cost_usd(usage: Usage, pricing: Pricing) -> float:
    """Cache reads/writes fall back to the input rate when no explicit rate is set."""
    per = 1_000_000
    read_rate = pricing.cache_read_per_mtok
    write_rate = pricing.cache_write_per_mtok
    return (
        usage.input_tokens * pricing.input_per_mtok
        + usage.output_tokens * pricing.output_per_mtok
        + usage.cache_read_tokens * (pricing.input_per_mtok if read_rate is None else read_rate)
        + usage.cache_write_tokens * (pricing.input_per_mtok if write_rate is None else write_rate)
    ) / per


@dataclass
class ModelSpend:
    calls: int = 0
    usage: Usage = field(default_factory=Usage)
    usd: float = 0.0


@dataclass
class Ledger:
    """Mutable spend accumulator. Safe under asyncio: updates are synchronous."""

    max_usd: float | None = None
    by_model: dict[str, ModelSpend] = field(default_factory=dict)

    @property
    def total_usd(self) -> float:
        return sum(s.usd for s in self.by_model.values())

    @property
    def total_usage(self) -> Usage:
        return sum((s.usage for s in self.by_model.values()), Usage())

    def record(self, model: str, usage: Usage, pricing: Pricing | None) -> float:
        spend = self.by_model.setdefault(model, ModelSpend())
        usd = cost_usd(usage, pricing) if pricing else 0.0
        spend.calls += 1
        spend.usage = spend.usage + usage
        spend.usd += usd
        return usd

    def check_budget(self) -> None:
        # Checked before each call: one in-flight call can overshoot by its own cost.
        if self.max_usd is not None and self.total_usd >= self.max_usd:
            raise BudgetExceededError(
                f"budget ${self.max_usd:.4f} reached (spent ${self.total_usd:.4f})"
            )


def with_cost_tracking(ledger: Ledger, pricing_for: PricingLookup) -> Middleware:
    """Record cost of every non-cached response; refuse calls once over budget."""

    def middleware(provider: Provider) -> Provider:
        async def complete(request: CompletionRequest) -> CompletionResponse:
            ledger.check_budget()
            response = await provider.complete(request)
            if not response.cached:
                ledger.record(request.model, response.usage, pricing_for(request.model))
            return response

        async def stream(request: CompletionRequest) -> AsyncIterator[StreamChunk]:
            ledger.check_budget()
            async for chunk in provider.stream(request):
                if chunk.response is not None:
                    ledger.record(request.model, chunk.response.usage, pricing_for(request.model))
                yield chunk

        return Provider(name=provider.name, complete=complete, stream=stream)

    return middleware
