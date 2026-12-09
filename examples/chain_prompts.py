"""Two-step prompt chain over versioned templates from config/prompt_templates.yaml."""

from __future__ import annotations

import asyncio

from _common import MODEL

from genai_template.client import build_client
from genai_template.prompt_engineering.chainer import Step, run_chain
from genai_template.prompt_engineering.templates import load_templates

NOTES = """Ops sync, 2026-12-08. Maria will rotate the staging API keys by Friday.
Dev to add a p95 latency alert on the RAG endpoint; no date set.
Release of v2.0 blocked until the eval suite runs in CI."""


async def main() -> None:
    templates = load_templates("config/prompt_templates.yaml")
    client = build_client()
    result = await run_chain(
        client,
        [
            Step(templates["extract_action_items"], output_key="text", model=MODEL),
            Step(templates["summarize"], output_key="summary", model=MODEL),
        ],
        {"notes": NOTES, "max_words": "40"},
    )
    print("Action items:\n", result.outputs["text"])
    print("\nSummary:\n", result.outputs["summary"])


if __name__ == "__main__":
    asyncio.run(main())
