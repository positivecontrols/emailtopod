"""Queue worker: turn each email in ~/emailtopod-queue/incoming into a delivered episode, one at a time.

A mail watcher (not included) drops trusted emails whose subject starts with 'pod:' (optionally after
Fwd:/Fw:/Re:) into incoming/ as raw RFC822. A systemd path unit starts this worker whenever incoming/ holds an
.eml; it drains the queue serially under a lock, so episodes never render concurrently.

  incoming/  -> processing/ -> done/    (episode delivered)
                           -> failed/  (a Signal message gives the reason, if configured)
"""

from __future__ import annotations

import email
import email.policy
import fcntl
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from . import config
from .signal_dm import send_dm
from .util import PIPELINE_ROOT

QUEUE = Path(os.path.expanduser(os.environ.get("EMAILTOPOD_QUEUE", "~/emailtopod-queue")))
QUIET = os.environ.get("EMAILTOPOD_QUIET") == "1"          # tests: no Signal messages
RUN_ARGS = os.environ.get("EMAILTOPOD_RUN_ARGS", "").split()  # tests: e.g. --no-deliver
POD_TAG = re.compile(r"^\s*((re|fw|fwd)\s*:\s*)*pod\s*:\s*", re.I)


def subject_of(eml: Path) -> str:
    try:
        with open(eml, "rb") as f:
            msg = email.message_from_binary_file(f, policy=email.policy.default)
        return POD_TAG.sub("", str(msg.get("Subject") or "")).strip() or "(no subject)"
    except Exception:
        return eml.name


def _move(src: Path, folder: str) -> Path:
    dest = QUEUE / folder / src.name
    if dest.exists():
        dest = dest.with_name(f"{dest.stem}-{int(time.time())}{dest.suffix}")
    os.replace(src, dest)
    return dest


def process(eml: Path) -> bool:
    subject = subject_of(eml)
    work = _move(eml, "processing")
    log = QUEUE / "logs" / f"{work.stem}.log"
    try:
        if not QUIET:
            send_dm(f"🎧 Got it: “{subject}”. Narrating now; I'll send the MP3 when it's done "
                "(roughly as long as the finished episode).")
    except Exception:
        pass  # an ack failure must not stop the episode
    with open(log, "w") as out:
        rc = subprocess.run([str(PIPELINE_ROOT / "bin/emailtopod"), "run", str(work), *RUN_ARGS],
                            stdout=out, stderr=subprocess.STDOUT).returncode
    if rc == 0:
        _move(work, "done")
        return True
    _move(work, "failed")
    tail = [l for l in log.read_text(errors="replace").splitlines() if l.strip()][-3:]
    reason = " | ".join(tail)[-400:] or f"exit code {rc}"
    try:
        if not QUIET:
            send_dm(f"⚠️ Couldn't finish “{subject}” (exit {rc}). Last lines: {reason}\n"
                f"The email is kept in {QUEUE / 'failed'}.")
    except Exception:
        pass
    return False


def wait_for_vllm(timeout: float = 1800) -> bool:
    """After a reboot the worker starts alongside vLLM, which takes minutes to load; requests before then are reset
    (seen 2026-10-20). Wait until /v1/models answers."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(config.LLM_MODELS_URL, timeout=10) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(15)
    return False


def main() -> int:
    for d in ("incoming", "processing", "done", "failed", "logs"):
        (QUEUE / d).mkdir(parents=True, exist_ok=True)
    lock = open(QUEUE / ".worker.lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return 0  # another worker is draining the queue
    # Anything left in processing/ was interrupted (reboot, crash): put it back in line.
    for leftover in sorted((QUEUE / "processing").glob("*.eml")):
        os.replace(leftover, QUEUE / "incoming" / leftover.name)
    if not wait_for_vllm():
        print("vLLM not answering after 30 min; leaving the queue for the next start", flush=True)
        return 1
    ok = True
    while True:
        items = sorted((QUEUE / "incoming").glob("*.eml"), key=lambda p: p.stat().st_mtime)
        if not items:
            break
        ok = process(items[0]) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
