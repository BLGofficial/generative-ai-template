"""Versioned prompt templates with strict `{{var}}` rendering.

Strictness is deliberate: a missing or misspelled variable raises instead of
shipping a prompt with a literal "{{name}}" in it.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from genai_template.handlers.errors import TemplateError

_VAR = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")


class PromptTemplate(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    version: int = 1
    template: str
    system: str | None = None
    description: str = ""
    defaults: dict[str, str] = Field(default_factory=dict)

    @property
    def variables(self) -> frozenset[str]:
        return frozenset(_VAR.findall(self.template + (self.system or "")))

    @property
    def prompt_id(self) -> str:
        return f"{self.name}@{self.version}"


class RenderedPrompt(BaseModel):
    model_config = ConfigDict(frozen=True)

    user: str
    system: str | None
    prompt_id: str


def load_templates(path: str | Path) -> dict[str, PromptTemplate]:
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return {
            name: PromptTemplate.model_validate({"name": name, **body})
            for name, body in (data.get("templates") or {}).items()
        }
    except (OSError, yaml.YAMLError, ValidationError, AttributeError) as exc:
        raise TemplateError(f"cannot load templates from {path}: {exc}") from exc


def render(template: PromptTemplate, **variables: object) -> RenderedPrompt:
    unknown = set(variables) - template.variables
    if unknown:
        raise TemplateError(f"{template.prompt_id}: unknown variables {sorted(unknown)}")
    values = {**template.defaults, **{k: str(v) for k, v in variables.items()}}
    missing = template.variables - set(values)
    if missing:
        raise TemplateError(f"{template.prompt_id}: missing variables {sorted(missing)}")

    def fill(text: str) -> str:
        return _VAR.sub(lambda m: values[m.group(1)], text)

    return RenderedPrompt(
        user=fill(template.template),
        system=fill(template.system) if template.system else None,
        prompt_id=template.prompt_id,
    )
