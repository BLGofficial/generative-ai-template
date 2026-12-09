"""Resolve a model alias (or raw model id) into an ordered fallback chain of routes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from genai_template.config import ModelConfig, Pricing, Settings
from genai_template.handlers.errors import ConfigError

_PREFIXES: tuple[tuple[str, str], ...] = (
    ("claude-", "anthropic"),
    ("gpt-", "openai"),
    ("o1", "openai"),
    ("o3", "openai"),
    ("o4", "openai"),
    ("fake", "fake"),
)


@dataclass(frozen=True)
class ModelRoute:
    alias: str
    provider: str
    model: str
    params: dict[str, Any] = field(default_factory=dict)
    pricing: Pricing | None = None


def infer_provider(model: str) -> str:
    """Provider *type* for a raw model id."""
    for prefix, provider in _PREFIXES:
        if model.startswith(prefix):
            return provider
    raise ConfigError(f"cannot infer provider for model {model!r}; add an alias in config")


def _route(alias: str, cfg: ModelConfig) -> ModelRoute:
    params = {
        k: v
        for k, v in {
            "max_tokens": cfg.max_tokens,
            "effort": cfg.effort,
            "temperature": cfg.temperature,
        }.items()
        if v is not None
    }
    return ModelRoute(alias, cfg.provider, cfg.model, params, cfg.pricing)


def _raw_model_route(model: str, settings: Settings) -> ModelRoute:
    kind = infer_provider(model)
    for name, provider in settings.providers.items():
        if provider.type == kind:
            pricing = next((m.pricing for m in settings.models.values() if m.model == model), None)
            return ModelRoute(model, name, model, {}, pricing)
    raise ConfigError(f"no configured provider of type {kind!r} for model {model!r}")


def resolve_chain(name: str | None, settings: Settings) -> tuple[ModelRoute, ...]:
    """Primary route followed by its configured fallbacks (one level, de-duplicated)."""
    name = name or settings.default_model
    if name not in settings.models:
        return (_raw_model_route(name, settings),)
    primary = settings.models[name]
    aliases = [name, *(f for f in primary.fallbacks if f != name)]
    return tuple(_route(a, settings.models[a]) for a in dict.fromkeys(aliases))
