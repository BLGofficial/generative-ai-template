"""`genai` command line. Every command works offline with `--model fake`."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from genai_template.agents.loop import run_agent
from genai_template.client import LLMClient, build_client
from genai_template.config import load_settings
from genai_template.handlers.errors import GenAIError
from genai_template.pipelines.chat import ChatSession, chat_turn
from genai_template.pipelines.rag import answer, ingest
from genai_template.retrieval.embeddings import hashing_embedder
from genai_template.retrieval.loaders import load_documents
from genai_template.retrieval.vector_store import load_index, save_index
from genai_template.skills import default_tools
from genai_template.utils.logging import configure_logging

DEFAULT_INDEX = "data/embeddings/index.json"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="genai", description=__doc__)
    p.add_argument("--config", help="path to model_config.yaml")
    p.add_argument("--log-level", default="WARNING")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("complete", help="one completion")
    c.add_argument("prompt")
    c.add_argument("--model")
    c.add_argument("--system")
    c.add_argument("--stream", action="store_true")

    ch = sub.add_parser("chat", help="interactive chat (exit with Ctrl-D or 'exit')")
    ch.add_argument("--model")
    ch.add_argument("--system")

    a = sub.add_parser("agent", help="run a task with built-in tools (calculator, clock)")
    a.add_argument("task")
    a.add_argument("--model")
    a.add_argument("--max-steps", type=int, default=8)

    i = sub.add_parser("ingest", help="index a folder of .md/.txt files")
    i.add_argument("path")
    i.add_argument("--index", default=DEFAULT_INDEX)
    i.add_argument("--max-chars", type=int, default=1200)
    i.add_argument("--overlap", type=int, default=200)
    i.add_argument("--dim", type=int, default=1024)

    q = sub.add_parser("ask", help="answer a question from an index, with sources")
    q.add_argument("question")
    q.add_argument("--index", default=DEFAULT_INDEX)
    q.add_argument("--model")
    q.add_argument("-k", type=int, default=4)

    sub.add_parser("models", help="list configured model aliases")
    return p


async def _complete(client: LLMClient, args: argparse.Namespace) -> None:
    if not args.stream:
        print((await client.complete(args.prompt, model=args.model, system=args.system)).text)
        return
    async for chunk in client.stream(args.prompt, model=args.model, system=args.system):
        print(chunk.text, end="", flush=True)
    print()


async def _chat(client: LLMClient, args: argparse.Namespace) -> None:
    session = ChatSession(system=args.system)
    while True:
        try:
            line = await asyncio.to_thread(input, "you> ")
        except EOFError:
            return
        if line.strip() in ("exit", "quit"):
            return
        if line.strip():
            session, response = await chat_turn(client, session, line, model=args.model)
            print(f"ai> {response.text}")


async def _agent(client: LLMClient, args: argparse.Namespace) -> None:
    result = await run_agent(
        client, args.task, default_tools(), model=args.model, max_steps=args.max_steps
    )
    for step in result.steps:
        for call, res in zip(step.response.tool_calls, step.tool_results, strict=True):
            print(f"  tool {call.name}({call.arguments}) -> {res.content}", file=sys.stderr)
    print(result.answer)
    if result.status != "completed":
        print(f"[stopped: {result.status}]", file=sys.stderr)


async def _ingest(args: argparse.Namespace) -> None:
    docs = load_documents(args.path)
    index = await ingest(
        docs, hashing_embedder(args.dim), max_chars=args.max_chars, overlap=args.overlap
    )
    Path(args.index).parent.mkdir(parents=True, exist_ok=True)
    save_index(index, args.index)
    print(f"indexed {len(docs)} documents, {len(index.entries)} chunks -> {args.index}")


async def _ask(client: LLMClient, args: argparse.Namespace) -> None:
    index = load_index(args.index)
    result = await answer(
        client,
        index,
        hashing_embedder(index.dim or 1024),
        args.question,
        k=args.k,
        model=args.model,
    )
    print(result.text)
    if result.sources:
        print("\nSources:")
        for n, hit in enumerate(result.sources, 1):
            print(f"  [{n}] {hit.chunk.source} (score {hit.score:.2f})")


def _models(args: argparse.Namespace) -> None:
    settings = load_settings(args.config)
    for alias, m in settings.models.items():
        mark = "*" if alias == settings.default_model else " "
        price = (
            f"${m.pricing.input_per_mtok}/${m.pricing.output_per_mtok} per MTok"
            if m.pricing
            else "-"
        )
        chain = f" -> {', '.join(m.fallbacks)}" if m.fallbacks else ""
        print(f"{mark} {alias:<10} {m.provider:<10} {m.model:<20} {price}{chain}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    configure_logging(level=args.log_level.upper())
    try:
        if args.command == "models":
            _models(args)
        elif args.command == "ingest":
            asyncio.run(_ingest(args))
        else:
            client = build_client(load_settings(args.config))
            handler = {"complete": _complete, "chat": _chat, "agent": _agent, "ask": _ask}
            asyncio.run(handler[args.command](client, args))
    except GenAIError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
