"""Delivery of a verified episode: copy into EMAILTOPOD_DELIVER_DIR, run EMAILTOPOD_DELIVER_CMD, notify Signal.

Delivery only ever adds a new file: an existing name gets a numeric suffix rather than being overwritten,
the copy is written under a temporary name and renamed into place, and its hash is checked before it is
announced. Nothing configured means the MP3 simply stays in the episode folder.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from . import config
from .signal_dm import send_dm
from .util import GateError, read_record, sha256_file, write_record


def safe_filename(text: str) -> str:
    text = re.sub(r'[\\/:*?"<>|\x00-\x1f]', " ", text)
    return re.sub(r"\s+", " ", text).strip()[:150]


def _copy_new(src: Path, folder: Path, name: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    dest, i = folder / name, 1
    while dest.exists():
        i += 1
        dest = folder / f"{Path(name).stem} ({i}).mp3"
    part = folder / f".{dest.name}.part"
    shutil.copyfile(src, part)
    part.rename(dest)
    return dest


def deliver(episode: Path, send_signal: bool = True) -> dict:
    verification = read_record(episode / "verification.json", "verification")
    if not verification["passed"]:
        raise GateError(f"verification failed: {verification['failures']}")
    master = read_record(episode / "master.json", "master")
    compact = episode / master["compact_mp3"]["file"]
    tags = master["tags"]
    name = safe_filename(f"{tags['date']} - {tags['artist']} - {tags['title']}") + ".mp3"

    record: dict = {"path": str(compact), "sha256": master["compact_mp3"]["sha256"]}
    if config.DELIVER_DIR:
        final = _copy_new(compact, config.DELIVER_DIR, name)
        if sha256_file(final) != master["compact_mp3"]["sha256"]:
            raise GateError(f"delivered copy hash mismatch for {final}")
        record["path"] = str(final)
    if config.DELIVER_CMD:
        p = subprocess.run([*config.DELIVER_CMD.split(), record["path"]], capture_output=True, text=True, timeout=900)
        if p.returncode != 0:
            raise GateError(f"delivery command failed ({p.returncode}): {p.stderr.strip()[:300]}")
        record["command"] = config.DELIVER_CMD

    minutes = master["duration_s"] / 60
    unresolved = sum(len(u["items"]) for u in verification["screening"]["unresolved"])
    message = (f"🎧 {tags['title']} — {tags['artist']} ({tags['date']})\n"
               f"{minutes:.0f} min, {master['compact_mp3']['bytes'] / 1e6:.1f} MB.\n"
               + (f"⚠️ {unresolved} spot(s) the checks couldn't confirm; see review/report.md in the episode folder."
                  if unresolved else "All chunks passed the Whisper/Parakeet checks.")
               + (f"\n⚠️ {len(verification.get('failed_figures', []))} figure(s) couldn't be described and were skipped."
                  if verification.get("failed_figures") else ""))
    signal = send_dm(message, [compact]) if send_signal else None
    record.update(signal=bool(signal), message=message)
    write_record(episode / "delivery.json", "delivery", record)
    return record
