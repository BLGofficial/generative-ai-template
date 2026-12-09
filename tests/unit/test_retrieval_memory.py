"""Chunking, hashing embedder, vector index, loaders, short/long-term memory."""

from __future__ import annotations

import asyncio
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from genai_template.handlers.errors import RetrievalError
from genai_template.llm.schemas import Message, ToolCall, ToolResult
from genai_template.memory.long_term import LongTermMemory, recall, remember
from genai_template.memory.short_term import trim_to_budget
from genai_template.retrieval.chunking import Document, chunk_document, chunk_text
from genai_template.retrieval.embeddings import hashing_embedder
from genai_template.retrieval.loaders import load_documents
from genai_template.retrieval.vector_store import VectorIndex, add, load_index, save_index, search

TEXT = (
    "Tides are caused by the Moon's gravity. The Sun contributes a smaller pull.\n\n"
    "Spring tides happen at new and full moon. Neap tides happen at quarter moons.\n\n"
    "Coral reefs need warm, clear, shallow water to thrive."
)


def test_chunk_text_bounds_and_overlap() -> None:
    chunks = chunk_text(TEXT, max_chars=90, overlap=40)
    assert all(0 < len(c) <= 90 for c in chunks)
    assert len(chunks) >= 3
    # overlap repeats whole sentences: chunk 1 starts with chunk 0's last sentence
    last_sentence = "The Sun contributes a smaller pull."
    assert chunks[0].endswith(last_sentence) and chunks[1].startswith(last_sentence)
    assert "\n\nSpring tides" in chunks[1]  # paragraph break preserved
    with pytest.raises(ValueError):
        chunk_text(TEXT, max_chars=50, overlap=50)


def test_chunk_text_hard_splits_giant_words() -> None:
    assert all(len(c) <= 10 for c in chunk_text("x" * 35, max_chars=10, overlap=0))


async def test_hashing_embedder_is_deterministic_and_semantic_enough() -> None:
    embed = hashing_embedder(dim=256)
    a, b, c = await embed(
        ["moon gravity tides", "tides from the moon's gravity", "coral reef water"]
    )
    assert a == (await embed(["moon gravity tides"]))[0]
    assert abs(sum(x * x for x in a) - 1.0) < 1e-9
    dot = lambda u, v: sum(x * y for x, y in zip(u, v, strict=True))  # noqa: E731
    assert dot(a, b) > dot(a, c)


async def test_hashing_embedder_matches_non_ascii_words() -> None:
    # Bulgarian README: Cyrillic must be tokenized, not dropped as ASCII-only noise.
    embed = hashing_embedder(dim=256)
    q, hit, miss = await embed(
        [
            "Как работи веригата от резервни модели?",
            "Веригата от резервни модели превключва при грешка на доставчика.",
            "Котките спят по шестнадесет часа на ден.",
        ]
    )
    dot = lambda u, v: sum(x * y for x, y in zip(u, v, strict=True))  # noqa: E731
    assert any(q)
    assert dot(q, hit) > dot(q, miss)


async def test_hashing_embedder_normalizes_unicode_forms() -> None:
    # NFD "й" (и + combining breve) appears in text from macOS and PDFs; it must
    # hash like NFC or the word splits in two.
    embed = hashing_embedder(dim=256)
    nfc, nfd = await embed(
        [unicodedata.normalize("NFC", "Йордан"), unicodedata.normalize("NFD", "Йордан")]
    )
    assert nfc == nfd


async def test_hashing_embedder_ascii_tokens_unchanged() -> None:
    # Underscores still split identifiers, so ASCII-only indexes keep their vectors.
    embed = hashing_embedder(dim=256)
    a, b = await embed(["complete_with_fallback", "complete with fallback"])
    assert a == b


async def test_index_search_save_load(tmp_path: Path) -> None:
    embed = hashing_embedder(dim=256)
    chunks = chunk_document(
        Document(id="d1", text=TEXT, source="notes.md"), max_chars=90, overlap=0
    )
    index = add(VectorIndex(), chunks, await embed([c.text for c in chunks]))
    (query,) = await embed(["what causes spring tides"])
    hits = search(index, query, k=2)
    assert "Spring tides" in hits[0].chunk.text and hits[0].score >= hits[1].score
    path = tmp_path / "index.json"
    save_index(index, path)
    assert load_index(path) == index
    with pytest.raises(RetrievalError):
        add(index, chunks[:1], [[1.0, 0.0]])


def test_save_index_creates_missing_folders(tmp_path: Path) -> None:
    # Library callers get the same behavior as `genai ingest`: a fresh path just works.
    path = tmp_path / "new" / "nested" / "index.json"
    save_index(VectorIndex(), path)
    assert load_index(path) == VectorIndex()


def test_save_index_concurrent_writers_never_collide(tmp_path: Path) -> None:
    # Writers to one path used to share `<name>.tmp`: one renamed it away under the
    # other (FileNotFoundError) or they interleaved into a torn file.
    embed = hashing_embedder(dim=64)
    chunks = chunk_document(
        Document(id="d", text=TEXT * 40, source="notes.md"), max_chars=60, overlap=0
    )
    vectors = asyncio.run(embed([c.text for c in chunks]))
    indexes = [add(VectorIndex(), chunks[: n * 20], vectors[: n * 20]) for n in (1, 2, 3, 4)]
    path = tmp_path / "index.json"
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(save_index, indexes[i % 4], path) for i in range(200)]
        for f in futures:
            f.result()  # re-raises any writer's exception
    assert load_index(path) in indexes
    assert [p.name for p in tmp_path.iterdir()] == ["index.json"]  # no temp files left


def test_save_index_file_mode_matches_a_normal_write(tmp_path: Path) -> None:
    # The atomic write must not narrow permissions (mkstemp files are 0600), or other
    # users/containers lose read access to the index.
    reference = tmp_path / "reference.json"
    reference.write_text("{}", encoding="utf-8")
    save_index(VectorIndex(), tmp_path / "index.json")
    assert (tmp_path / "index.json").stat().st_mode == reference.stat().st_mode


def test_load_documents(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_text("# A\nalpha", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("beta", encoding="utf-8")
    (tmp_path / "skip.bin").write_bytes(b"\x00")
    for junk in (".pytest_cache", ".venv/lib", "node_modules/pkg"):
        (tmp_path / junk).mkdir(parents=True)
        (tmp_path / junk / "README.md").write_text("noise", encoding="utf-8")
    docs = load_documents(tmp_path)
    assert [(d.id, d.text) for d in docs] == [("a.md", "# A\nalpha"), ("sub/b.txt", "beta")]


def test_trim_keeps_tool_pairs_and_starts_with_user() -> None:
    call = ToolCall(id="t", name="f", arguments={})
    history = [
        Message(role="user", content="a" * 400),
        Message(role="assistant", content="b" * 400),
        Message(role="user", content="question"),
        Message(role="assistant", tool_calls=(call,)),
        Message(role="user", tool_results=(ToolResult(tool_call_id="t", content="r" * 40),)),
        Message(role="assistant", content="answer"),
    ]
    trimmed = trim_to_budget(history, max_tokens=40)
    assert trimmed[0].role == "user" and not trimmed[0].tool_results
    assert trimmed == tuple(history[2:])
    # over budget: fall back to the minimal valid suffix (from the last plain user turn)
    assert trim_to_budget(history, max_tokens=3) == tuple(history[2:])


async def test_long_term_memory_recall() -> None:
    mem = LongTermMemory(embedder=hashing_embedder(dim=256))
    for fact in (
        "User prefers dark mode",
        "User's timezone is Europe/Sofia",
        "Project uses pgvector",
    ):
        mem = await remember(mem, fact)
    assert (await recall(mem, "which timezone is the user in", k=1)) == [
        "User's timezone is Europe/Sofia"
    ]
