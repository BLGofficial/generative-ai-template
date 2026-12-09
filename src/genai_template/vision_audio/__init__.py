"""Multimodal processing — NOT IMPLEMENTED in v2.0 (deliberately out of MVP scope).

Planned for v2.1: image/PDF content parts in `Message` (base64 + media type) mapped to
Anthropic `image`/`document` blocks and OpenAI `image_url` parts; audio via a
transcription provider. The functions below exist so imports from the v1 layout
fail loudly with a pointer, instead of silently doing nothing.
"""

from __future__ import annotations

from pathlib import Path

_PLANNED = "vision_audio is planned for v2.1; see module docstring and README roadmap"


def describe_image(path: str | Path, prompt: str = "Describe this image.") -> str:
    raise NotImplementedError(_PLANNED)


def transcribe_audio(path: str | Path) -> str:
    raise NotImplementedError(_PLANNED)
