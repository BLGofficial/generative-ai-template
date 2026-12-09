"""Chat + RAG pipelines and the CLI, offline."""

from __future__ import annotations

from pathlib import Path

import pytest

from genai_template.cli import main
from genai_template.client import build_client
from genai_template.config import Settings
from genai_template.llm.providers.fake import make_fake_provider
from genai_template.llm.schemas import CompletionRequest
from genai_template.pipelines.chat import ChatSession, chat_turn
from genai_template.pipelines.rag import answer, ingest
from genai_template.retrieval.chunking import Document
from genai_template.retrieval.embeddings import hashing_embedder

REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"


async def test_chat_turn_accumulates_history(fake_settings: Settings) -> None:
    calls: list[CompletionRequest] = []
    client = build_client(fake_settings, providers={"fake": make_fake_provider(calls=calls)})
    session = ChatSession(system="be brief")
    session, r1 = await chat_turn(client, session, "hi")
    session, r2 = await chat_turn(client, session, "again")
    assert (r1.text, r2.text) == ("echo: hi", "echo: again")
    assert [m.role for m in session.messages] == ["user", "assistant", "user", "assistant"]
    assert calls[1].system == "be brief" and len(calls[1].messages) == 3


async def test_rag_answer_wraps_context_and_returns_sources(fake_settings: Settings) -> None:
    calls: list[CompletionRequest] = []
    client = build_client(
        fake_settings, providers={"fake": make_fake_provider(["cited [1]"], calls=calls)}
    )
    embed = hashing_embedder(dim=256)
    docs = [
        Document(id="tides.md", text="Spring tides occur at new and full moon.", source="tides.md"),
        Document(id="reef.md", text="Coral reefs need warm shallow water.", source="reef.md"),
    ]
    index = await ingest(docs, embed)
    result = await answer(client, index, embed, "When do spring tides occur?", k=1)
    assert result.text == "cited [1]" and result.sources[0].chunk.source == "tides.md"
    prompt = calls[0].messages[0].content
    assert '<document index="1" source="tides.md">' in prompt and "Coral" not in prompt
    assert calls[0].metadata["prompt"] == "rag_answer@1"


def test_cli_complete_and_models(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GENAI_CONFIG_DIR", str(REPO_CONFIG))
    assert main(["complete", "ping", "--model", "fake"]) == 0
    assert capsys.readouterr().out.strip() == "echo: ping"
    assert main(["models"]) == 0
    out = capsys.readouterr().out
    assert "claude-opus-5-5" in out and "fake" in out


def test_cli_ingest_and_ask(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GENAI_CONFIG_DIR", str(REPO_CONFIG))
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "tides.md").write_text(
        "Spring tides occur at full moon.", encoding="utf-8"
    )
    index = tmp_path / "index.json"
    assert main(["ingest", str(tmp_path / "docs"), "--index", str(index)]) == 0
    assert index.is_file()
    capsys.readouterr()
    assert main(["ask", "when are spring tides?", "--index", str(index), "--model", "fake"]) == 0
    out = capsys.readouterr().out
    assert "tides.md" in out


def test_cli_reports_errors_with_exit_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("GENAI_CONFIG_DIR", str(REPO_CONFIG))
    assert main(["complete", "x", "--model", "mystery-model"]) == 2
    assert "cannot infer provider" in capsys.readouterr().err
