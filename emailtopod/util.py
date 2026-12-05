"""Shared helpers: hashing, atomic writes, schema-versioned JSON records."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
PIPELINE_ROOT = Path(__file__).resolve().parent.parent
from .config import EPISODES_ROOT  # noqa: E402,F401  (kept here for existing imports)
MODELS_ROOT = PIPELINE_ROOT / "models"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def write_record(path: Path, kind: str, payload: dict[str, Any]) -> None:
    """Write a schema-versioned JSON record atomically."""
    record = {"schema": f"emailtopod.{kind}", "schema_version": SCHEMA_VERSION,
              "written_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **payload}
    atomic_write_text(path, json.dumps(record, indent=2, ensure_ascii=False) + "\n")


def read_record(path: Path, kind: str) -> dict[str, Any]:
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema") != f"emailtopod.{kind}":
        raise ValueError(f"{path}: expected schema emailtopod.{kind}, got {record.get('schema')}")
    if record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: unsupported schema_version {record.get('schema_version')}")
    return record


class GateError(RuntimeError):
    """A verification gate failed; the stage must not proceed."""
