"""`@tool`: turn a typed Python function into a validated, schema-described tool."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property
from typing import Any, get_type_hints, overload

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from genai_template.llm.schemas import ToolCall, ToolResult, ToolSpec

MAX_RESULT_CHARS = 20_000  # a runaway tool result would otherwise flood the context window


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    args_model: type[BaseModel]
    timeout_s: float | None = 30.0

    @cached_property
    def spec(self) -> ToolSpec:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        return ToolSpec(name=self.name, description=self.description, parameters=schema)


def _args_model(fn: Callable[..., Any], name: str) -> type[BaseModel]:
    hints = get_type_hints(fn, include_extras=True)
    fields: dict[str, Any] = {
        p.name: (hints.get(p.name, Any), ... if p.default is inspect.Parameter.empty else p.default)
        for p in inspect.signature(fn).parameters.values()
    }
    return create_model(f"{name}_args", __config__=ConfigDict(extra="forbid"), **fields)


def _make(
    fn: Callable[..., Any], name: str | None, description: str | None, timeout_s: float | None
) -> Tool:
    tool_name = name or fn.__name__
    doc = description or inspect.getdoc(fn) or tool_name
    return Tool(tool_name, doc.strip().split("\n\n")[0], fn, _args_model(fn, tool_name), timeout_s)


@overload
def tool(fn: Callable[..., Any], /) -> Tool: ...
@overload
def tool(
    *, name: str | None = None, description: str | None = None, timeout_s: float | None = 30.0
) -> Callable[[Callable[..., Any]], Tool]: ...
def tool(
    fn: Callable[..., Any] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    timeout_s: float | None = 30.0,
) -> Tool | Callable[[Callable[..., Any]], Tool]:
    """Decorator. Schema comes from type hints (use `Annotated[..., Field(description=)]`
    for argument docs); description from the docstring's first paragraph."""
    if fn is not None:
        return _make(fn, name, description, timeout_s)
    return lambda f: _make(f, name, description, timeout_s)


def _serialize(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    if len(text) > MAX_RESULT_CHARS:
        return f"{text[:MAX_RESULT_CHARS]}\n[truncated {len(text) - MAX_RESULT_CHARS} chars]"
    return text


async def execute_tool_call(tools: Mapping[str, Tool], call: ToolCall) -> ToolResult:
    """Run one call. Never raises: failures become `is_error` results the model can read
    and recover from, instead of aborting the whole agent run."""

    def error(msg: str) -> ToolResult:
        return ToolResult(tool_call_id=call.id, content=msg, is_error=True)

    t = tools.get(call.name)
    if t is None:
        return error(f"unknown tool {call.name!r}; available: {', '.join(sorted(tools))}")
    if "__invalid_json__" in call.arguments:
        return error("tool arguments were not valid JSON; resend them as a JSON object")
    try:
        args = t.args_model.model_validate(call.arguments)
    except ValidationError as exc:
        return error(f"invalid arguments: {exc}")
    kwargs = {k: getattr(args, k) for k in type(args).model_fields}
    try:
        async with asyncio.timeout(t.timeout_s):
            if inspect.iscoroutinefunction(t.fn):
                value = await t.fn(**kwargs)
            else:
                # NB: a timed-out thread keeps running; keep sync tools short or make them async
                value = await asyncio.to_thread(t.fn, **kwargs)
    except TimeoutError:
        return error(f"tool {t.name!r} timed out after {t.timeout_s}s")
    except Exception as exc:
        return error(f"{type(exc).__name__}: {exc}")
    return ToolResult(tool_call_id=call.id, content=_serialize(value))
