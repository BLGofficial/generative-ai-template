---
title: "generative-ai-template v2.0 — working Python core (MVP)"
status: done
created: 2026-12-09
size: large
---

## 요구사항

- Rebuild HeyNina101/generative_ai_project as a working framework. The reference repo is an empty skeleton: every .py, YAML, Dockerfile and requirements file is 0 bytes `[confirmed: git clone, 2026-12-09]`
- Keep the reference module names (llm, fallback, guardrails, handlers, prompt_engineering, agents, memory, retrieval, pipelines, skills, utils, vision_audio) for lineage
- Offline-first: full test suite runs with a fake provider and needs no API keys

## 결정

- Scope: Core MVP (user answer: "Core MVP (Recommended)")
- Stack: Python 3.12+, uv, ruff, mypy strict, pytest (user answer: "Python 3.12+ (Recommended)")
- TDD: tests written before each module (user answer: "Yes, TDD (Recommended)")
- Functional core: Provider = record of async callables, Middleware = Provider->Provider HOF; thin facade `LLMClient`
- Provider SDKs are optional extras (`[anthropic]`, `[openai]`); SDK internal retries disabled, our retry policy is the single source
- Anthropic: default model claude-opus-5-5; temperature never sent (rejected on current API); assistant content blocks round-tripped raw (preserved thinking)
- Out of scope (follow-ups): eval harness, MCP client, vision/audio (marked stubs), notebooks, pgvector backend

## 구현 계획

1. Scaffold: pyproject, config YAMLs, errors (handlers)
2. llm: schemas, fake/anthropic/openai providers, router
3. fallback + utils: retry/fallback, cache, rate limiter, tokens, cost, logging
4. guardrails: PII, validators, injection heuristic
5. prompt_engineering: templates, few-shot, chain
6. client facade + CLI
7. agents (tool decorator, loop, planner/executor), skills (calculator)
8. retrieval (chunking, hashing embedder, vector index), memory, pipelines (chat, rag)
9. examples, Dockerfile, CI, README

## 완료 조건

- `uv run ruff check .` (exit 0)
- `uv run ruff format --check .` (exit 0)
- `uv run mypy src` (exit 0)
- `uv run pytest -q` (exit 0)
- `uv run python examples/basic_completion.py` (exit 0, offline fake provider)

## 검증 결과

Run 2026-12-09, Python 3.13 local (CI matrix adds 3.12):

- `uv sync --locked`: exit 0
- `uv run ruff check .`: All checks passed
- `uv run ruff format --check .`: 71 files already formatted
- `uv run mypy src` (strict): no issues in 49 source files
- `uv run pytest -q`: 76 passed, 3 deselected (live)
- `examples/*.py` offline: all exit 0
- NOT verified: `docker build` (Docker Hub returned 429 on an anonymous pull); live API tests (no keys in session); Anthropic beta `fallbacks="default"` path against the real API
