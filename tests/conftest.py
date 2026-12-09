"""Shared fixtures: an offline Settings object wired to the fake provider."""

from __future__ import annotations

import pytest

from genai_template.config import Settings


@pytest.fixture
def fake_settings() -> Settings:
    return Settings.model_validate(
        {
            "default_model": "primary",
            "providers": {"fake": {"type": "fake"}, "fake2": {"type": "fake"}},
            "models": {
                "primary": {
                    "provider": "fake",
                    "model": "fake-large",
                    "max_tokens": 512,
                    "fallbacks": ["backup"],
                    "pricing": {"input_per_mtok": 4.0, "output_per_mtok": 20.0},
                },
                "backup": {
                    "provider": "fake2",
                    "model": "fake-small",
                    "pricing": {"input_per_mtok": 0.1, "output_per_mtok": 0.5},
                },
            },
            "runtime": {
                "retry": {"max_attempts": 2, "base_delay_s": 0.0, "max_delay_s": 0.0},
                "rate_limit": {"default": {"requests_per_s": 1000, "burst": 1000}},
            },
        }
    )
