"""Every machine- or person-specific setting, from environment variables. Nothing here is a secret."""

from __future__ import annotations

import os
from pathlib import Path


def _path(var: str, default: str | None) -> Path | None:
    v = os.environ.get(var, default)
    return Path(os.path.expanduser(v)) if v else None


# OpenAI-compatible vision LLM (figure descriptions, include/exclude decisions, pronunciation, ASR judge).
LLM_URL = os.environ.get("EMAILTOPOD_LLM_URL", "http://127.0.0.1:8000/v1/chat/completions")
LLM_MODEL = os.environ.get("EMAILTOPOD_LLM_MODEL", "local-vision-model")
LLM_MODELS_URL = LLM_URL.rsplit("/chat/completions", 1)[0] + "/models"

EPISODES_ROOT = _path("EMAILTOPOD_EPISODES", "~/emailtopod-episodes")

# Delivery: copy the finished MP3 into DELIVER_DIR and/or run DELIVER_CMD with the MP3's path as its one
# argument (an scp, a podcast-feed update, ...). Neither set: the episode stays in its episode folder.
DELIVER_DIR = _path("EMAILTOPOD_DELIVER_DIR", None)
DELIVER_CMD = os.environ.get("EMAILTOPOD_DELIVER_CMD", "")

# Optional Signal notification through a signal-cli JSON-RPC daemon. SIGNAL_TO unset = no Signal at all.
SIGNAL_RPC = os.environ.get("EMAILTOPOD_SIGNAL_RPC", "http://127.0.0.1:8080/api/v1/rpc")
SIGNAL_TO = os.environ.get("EMAILTOPOD_SIGNAL_TO", "")

# Optional JSON list of PDF-newsletter profiles (see examples/newsletter-profiles.example.json).
PROFILES_FILE = _path("EMAILTOPOD_PROFILES", None)
