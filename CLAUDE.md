# CLAUDE.md

Python 3.12+ GenAI template. Package: `src/genai_template`. Tooling: uv, ruff, mypy strict, pytest.

## Gate (all must pass before claiming done)

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest -q
```

## Architecture rules

- Functional core: `Provider` = record of async `complete`/`stream`; middleware = `Provider -> Provider`
  (`llm/providers/base.py`). New cross-cutting behavior = new middleware, not a subclass.
- Stack order lives in `client.build_client`; reason is in its docstring. Don't reorder casually
  (cache must stay inside cost and outside rate limiting).
- Schemas in `llm/schemas.py` are frozen pydantic models. Update with `model_copy(update=...)`.
- Adapters: pure `to_*_params` / `from_*` mapping functions plus a thin SDK factory. Unit-test the mapping
  without network. SDK retries stay disabled (`max_retries=0`).
- Anthropic: never send `temperature`. Replay assistant `raw` blocks unchanged. Default model `claude-opus-5-5`.
- Every error crossing a module boundary is a `GenAIError` subclass (`handlers/errors.py`).
- Tests run offline via `make_fake_provider`. Real-API tests are `@pytest.mark.live` only.
- TDD: write the failing test first.

## Layout

config/ (YAML: models+runtime, prompts, logging) · examples/ (offline by default) ·
tests/{unit,integration,live} · docs/plans/ (plan files)
