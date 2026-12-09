"""Load text documents from disk."""

from __future__ import annotations

import os
from collections.abc import Sequence
from fnmatch import fnmatch
from pathlib import Path

from genai_template.retrieval.chunking import Document

DEFAULT_PATTERNS = ("*.md", "*.txt", "*.rst")
# Dependency/tool dirs hold thousands of third-party READMEs that would drown real docs.
SKIP_DIRS = frozenset({"node_modules", "site-packages", "venv", "__pycache__"})


def _walk(base: Path, patterns: Sequence[str]) -> list[Path]:
    found: set[Path] = set()
    for dirpath, dirnames, filenames in os.walk(base):
        # prune in place so os.walk never descends into .venv / node_modules at all
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in SKIP_DIRS]
        found.update(
            Path(dirpath, f) for f in filenames if any(fnmatch(f, pat) for pat in patterns)
        )
    return sorted(found)


def load_documents(root: str | Path, patterns: Sequence[str] = DEFAULT_PATTERNS) -> list[Document]:
    """Recursively load matching files, sorted for deterministic ids. Ids are POSIX
    paths relative to `root`. Hidden and dependency directories are skipped;
    undecodable files are skipped, not fatal."""
    base = Path(root)
    paths = _walk(base, patterns)
    docs = []
    for path in paths:
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        rel = path.relative_to(base).as_posix()
        docs.append(Document(id=rel, text=text, source=rel))
    return docs
