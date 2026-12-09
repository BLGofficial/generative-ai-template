# generative-ai-template v2.0

A working, provider-agnostic Python template for production GenAI apps: routing, retries,
fallback chains, caching, rate limits, cost budgets, guardrails, versioned prompts, a
tool-calling agent, and RAG. Every feature runs offline against a deterministic fake
provider, so the test suite and the examples need no API keys.

v2.0 rebuilds the layout of [HeyNina101/generative_ai_project](https://github.com/HeyNina101/generative_ai_project).
That repo is a structure-only skeleton: all of its `.py`, YAML, `Dockerfile` and
`requirements.txt` files are empty. v2.0 keeps the module names and implements them.

## Quickstart

```bash
uv sync                                  # Python 3.12+, installs dev deps + both SDKs
uv run genai models                      # list aliases (* = default)
uv run genai complete "hello" --model fake
uv run genai agent "What is 17% of 2340?" --model fake
uv run genai ingest docs/ && uv run genai ask "What is in scope?" --model fake
```

Real providers: `ant auth login` (or set `ANTHROPIC_API_KEY`) and/or `OPENAI_API_KEY`, then
drop `--model fake` (default alias `smart` = `claude-opus-5-5`, falling back to `balanced`
and then `fast`).

```python
import asyncio
from pydantic import BaseModel
from genai_template.client import build_client


class Verdict(BaseModel):
    label: str
    confidence: float


async def main() -> None:
    client = build_client()  # reads config/model_config.yaml
    r = await client.complete("Explain RAG in one line.")  # retry + fallback + cache + cost
    v = await client.structured(
        "Classify: 'WIN A FREE CRUISE'", Verdict
    )  # validated, self-repairing
    async for chunk in client.stream("Write a haiku about latency."):
        print(chunk.text, end="")
    print(client.ledger.total_usd)


asyncio.run(main())
```

## Architecture

```
LLMClient.complete(prompt, model="smart")
  └─ router: alias -> [smart, balanced, fast]       fallback chain (llm/router.py)
      └─ per provider, outermost first:
         logging -> guardrails -> cost/budget -> cache -> rate limit -> retry -> SDK adapter
```

- **Provider** is a record of two async functions (`complete`, `stream`). **Middleware** is
  `Provider -> Provider`. Every cross-cutting concern is one composable function, testable on
  its own.
- Cache sits *inside* cost (hits are never billed) and *outside* the rate limiter (hits use no
  quota). It deduplicates concurrent identical misses (single-flight) and never stores truncated
  or refused answers.
- Retries back off exponentially with jitter and honor `retry-after`. SDK-internal retries are
  off, so attempts never multiply. Fallback moves to the next route on provider errors only.
  Guardrail, budget and validation errors would fail the same way everywhere.
- Streams retry and fall back only before the first chunk. After that, a replay would duplicate
  text.

| v1 module (empty) | v2 implementation |
| --- | --- |
| `llm/` | neutral schemas; Anthropic, OpenAI(-compatible) and fake adapters; alias router |
| `fallback/` | `RetryPolicy`, `with_retry`, `complete_with_fallback`, `stream_with_fallback` |
| `handlers/` | typed error hierarchy and SDK-exception classifier (`retryable`, `retry_after`) |
| `guardrails/` | PII redaction (Luhn/mod-97 checked), JSON/schema validation, injection tripwire |
| `prompt_engineering/` | versioned YAML templates (strict render), few-shot, chains |
| `agents/` | `@tool` decorator (schema from type hints), agent loop with approval hook, planner/executor |
| `skills/` | safe AST calculator (DoS-guarded), UTC clock |
| `retrieval/` | sentence-aware chunker, hashing embedder (offline), vector index, loaders, OpenAI embedder |
| `memory/` | token-budget window that never orphans tool results; vector long-term memory |
| `pipelines/` | immutable chat sessions; RAG with `<document>`-fenced context and citations |
| `utils/` | TTL/LRU cache, token bucket, cost ledger, token estimates, JSON logging with PII filter |
| `vision_audio/` | stubs that raise `NotImplementedError` (planned for v2.1) |

## Provider notes

- **Anthropic** (`anthropic>=2.18`): default model `claude-opus-5-5` with explicit `effort`.
  `temperature` is never sent because the current API rejects it. Assistant turns replay their
  original content blocks, so thinking blocks survive multi-turn tool use. Server-side refusal
  fallback (`fallbacks="default"`) is on for models that support it; turn it off with
  `server_fallbacks: false`.
- **OpenAI**: uses Chat Completions on purpose, so the same adapter serves Ollama, vLLM,
  LM Studio and OpenRouter through `base_url` (see the `local` provider in config).
- Usage is normalized: `input_tokens` excludes cache reads on every provider, so costs compare
  across providers.

## Configuration

`config/model_config.yaml` holds providers, aliases with fallbacks and pricing, and runtime
policy (retry, cache, rate limits, guardrails, `budget_usd`, `log_content`). Override its
location with `GENAI_CONFIG_DIR` and the default alias with `GENAI_DEFAULT_MODEL`. When no
config is found, the client falls back to an offline fake-only setup.

`config/prompt_templates.yaml` holds versioned prompts. Every call made from a template logs
`prompt: name@version`, so each output traces back to the exact wording that produced it.
Prompts and outputs are never logged unless `log_content: true`.

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy src && uv run pytest -q
uv run pytest -m live          # real APIs; needs ANTHROPIC_API_KEY; costs money
docker build -t genai . && docker run --rm genai models
```

Examples in `examples/` run offline. Set `GENAI_MODEL=smart` to use Claude.

## Roadmap (not in v2.0)

- Eval harness (datasets, graders, regression gate in CI)
- MCP client for external tool servers; Anthropic server tools (web search, code execution)
- Multimodal content parts (images, PDFs, audio)
- pgvector / Qdrant backends behind the same `add` / `search` signatures
- OpenTelemetry tracing

## License

Apache-2.0. See `LICENSE` and `NOTICE`.
