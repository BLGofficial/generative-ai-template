"""Built-in tools. Add your own with `@tool` from `genai_template.agents.tools`."""

from __future__ import annotations

from datetime import UTC, datetime

from genai_template.agents.tools import Tool, tool
from genai_template.skills.calculator import calculator


@tool
def utc_now() -> str:
    """Current date and time in UTC (ISO 8601). Models have no clock; use this for 'today'."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def default_tools() -> list[Tool]:
    return [calculator, utc_now]


__all__ = ["calculator", "default_tools", "utc_now"]
