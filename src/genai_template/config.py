"""Typed settings loaded from `config/model_config.yaml` with env overrides.

Resolution order for the config file: explicit path > $GENAI_CONFIG_DIR >
./config > built-in offline defaults (fake provider only), so the CLI and examples
always run, even outside the repo.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, model_validator

from genai_template.handlers.errors import ConfigError
from genai_template.llm.schemas import Effort

CONFIG_FILE = "model_config.yaml"


class ProviderConfig(BaseModel):
    type: Literal["anthropic", "openai", "fake"]
    api_key_env: str | None = None
    base_url: str | None = None
    timeout_s: float = 600.0
    server_fallbacks: bool = True  # anthropic only
    max_tokens_param: str = (
        "max_completion_tokens"  # openai only; some local servers need max_tokens
    )


class Pricing(BaseModel):
    """USD per million tokens."""

    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float | None = None
    cache_write_per_mtok: float | None = None


class ModelConfig(BaseModel):
    provider: str
    model: str
    max_tokens: int | None = None
    effort: Effort | None = None
    temperature: float | None = None
    fallbacks: list[str] = Field(default_factory=list)
    pricing: Pricing | None = None


class RetryConfig(BaseModel):
    max_attempts: int = Field(default=3, ge=1)
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0


class CacheConfig(BaseModel):
    enabled: bool = True
    ttl_s: float = 3600.0
    max_entries: int = 1024


class RateLimitConfig(BaseModel):
    requests_per_s: float = Field(default=5.0, gt=0)
    burst: int = Field(default=10, ge=1)


class GuardrailsConfig(BaseModel):
    redact_input_pii: bool = False
    redact_output_pii: bool = False
    injection_block_threshold: float | None = None  # 0..1; None disables blocking
    max_output_chars: int | None = None


class RuntimeConfig(BaseModel):
    retry: RetryConfig = RetryConfig()
    cache: CacheConfig = CacheConfig()
    rate_limit: dict[str, RateLimitConfig] = Field(
        default_factory=lambda: {"default": RateLimitConfig()}
    )
    guardrails: GuardrailsConfig = GuardrailsConfig()
    budget_usd: float | None = None
    log_content: bool = False  # never log prompts/outputs unless explicitly enabled

    def rate_limit_for(self, provider: str) -> RateLimitConfig:
        return self.rate_limit.get(provider) or self.rate_limit.get("default") or RateLimitConfig()


class Settings(BaseModel):
    default_model: str
    providers: dict[str, ProviderConfig]
    models: dict[str, ModelConfig] = Field(default_factory=dict)
    runtime: RuntimeConfig = RuntimeConfig()

    @model_validator(mode="after")
    def _check_refs(self) -> Settings:
        for alias, m in self.models.items():
            if m.provider not in self.providers:
                raise ValueError(f"model {alias!r} uses unknown provider {m.provider!r}")
            missing = [f for f in m.fallbacks if f not in self.models]
            if missing:
                raise ValueError(f"model {alias!r} has unknown fallbacks {missing}")
        return self


OFFLINE_DEFAULTS: dict[str, Any] = {
    "default_model": "fake",
    "providers": {"fake": {"type": "fake"}},
    "models": {"fake": {"provider": "fake", "model": "fake-echo"}},
}


def find_config_dir(env: Mapping[str, str] = os.environ) -> Path | None:
    for candidate in (env.get("GENAI_CONFIG_DIR"), "config"):
        if candidate and (Path(candidate) / CONFIG_FILE).is_file():
            return Path(candidate)
    return None


def load_settings(path: str | Path | None = None, env: Mapping[str, str] = os.environ) -> Settings:
    """Load and validate settings; `GENAI_DEFAULT_MODEL` overrides `default_model`."""
    if path is None:
        found = find_config_dir(env)
        path = found / CONFIG_FILE if found else None
    try:
        data: dict[str, Any] = (
            yaml.safe_load(Path(path).read_text(encoding="utf-8"))
            if path
            else dict(OFFLINE_DEFAULTS)
        )
        if env.get("GENAI_DEFAULT_MODEL"):
            data["default_model"] = env["GENAI_DEFAULT_MODEL"]
        return Settings.model_validate(data)
    except (OSError, yaml.YAMLError, ValidationError) as exc:
        raise ConfigError(f"invalid config {path or '<defaults>'}: {exc}") from exc
