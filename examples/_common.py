"""Shared example setup. Examples run offline by default (fake provider).

Set GENAI_MODEL=smart (Claude Opus 5.5) or any alias from config/model_config.yaml
to hit a real provider.
"""

from __future__ import annotations

import os

MODEL = os.environ.get("GENAI_MODEL", "fake")
OFFLINE = MODEL == "fake"
