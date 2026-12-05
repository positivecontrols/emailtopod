"""emailtopod: forwarded email -> verified, narrated MP3, fully local.

usage:
  emailtopod run <file.eml> [--until STAGE] [--no-deliver] [--no-signal]
  emailtopod status <episode_dir>

Stages: ingest, blocks, figures, plan, edits, script, render, master, verify, deliver.
Each stage writes its own schema-versioned record and is safe to re-run; the GPU services are
started only for the render stage and are always stopped afterwards.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from .blocks import build_blocks
from .deliver import deliver
from .figures import describe_figures, render_review_markdown
from .ingest import ingest
from .master import build_master
from .plan import build_plan
from .pronounce import build_edits
from .render import Renderer
from .script import build_script
from .util import PIPELINE_ROOT, GateError, read_record, write_record
from .verify import verify

STAGES = ["ingest", "blocks", "figures", "plan", "edits", "script", "render", "master", "verify", "deliver"]


MONTHS = {m: i for i, m in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                                       "september", "october", "november", "december"], 1)}


def _loose_date(text: str) -> str | None:
    """'Wednesday, 30 September 2026 00:00:32' or 'Wednesday, September 30th, 2026 at 6:22 AM' -> 2026-09-30."""
    t = text.lower()
    m = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([a-z]+)\s+(\d{4})", t) or None
    if m and m.group(2) in MONTHS:
        return f"{int(m.group(3)):04d}-{MONTHS[m.group(2)]:02d}-{int(m.group(1)):02d}"
    m = re.search(r"\b([a-z]+)\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", t)
    if m and m.group(1) in MONTHS:
        return f"{int(m.group(3)):04d}-{MONTHS[m.group(1)]:02d}-{int(m.group(2)):02d}"
    try:
        from email.utils import parsedate_to_datetime
        return parsedate_to_datetime(text).strftime("%Y-%m-%d")
    except (TypeError, ValueError):
        return None


def episode_tags(episode: Path) -> dict:
    """Title/author/date for the MP3: the original author of a forwarded email, not the forwarder."""
    source = read_record(episode / "source.json", "source")
    blocks = read_record(episode / "blocks.json", "blocks")["blocks"]
    subject = source["headers"].get("Subject") or "Untitled email"
    author = re.sub(r"\s*<.*?>", "", source["headers"].get("From") or "").strip('" ') or "Unknown sender"
    date = "undated"
    try:
        from email.utils import parsedate_to_datetime
        date = parsedate_to_datetime(source["headers"]["Date"]).strftime("%Y-%m-%d")
    except (KeyError, TypeError, ValueError):
        pass
    # Forward chains nest (a Proton "Forwarded Message: From: <you>" wrapping an Outlook "From: <author>"): the
    # LAST forward header near the top is the original author; the first one is just you forwarding it.
    headers = [b["text"] for b in blocks[:8] if b["kind"] == "text"
               and re.search(r"(?i)(^|message\W*)from:\s", b["text"][:200]) and re.search(r"(?i)\bsubject:", b["text"])]
    fwd = headers[-1] if headers else None
    if fwd:
        m = re.search(r"(?i)from:\s*(.+?)\s*(<|sent:|date:)", fwd)
        if m:
            author = m.group(1).strip('" ')
        m = re.search(r"(?i)subject:\s*(.+?)\s*(?=\b(?:to|cc|bcc|date|sent|from):\s|$)", fwd)
        if m:
            subject = m.group(1)
        m = re.search(r"(?i)(?:sent|date):\s*(.+?)\s*(?=\b(?:to|cc|bcc|subject|from):\s|$)", fwd)
        if m:
            date = _loose_date(m.group(1)) or date
    title = re.sub(r"^\s*((fw|fwd|re|pod)\s*:\s*|\[external\]\s*)+", "", subject, flags=re.I).strip() or "Untitled email"
    pdf = source.get("pdf") or {}
    if pdf.get("newsletter"):  # the PDF names the publication, issue title and date; the email is just a carrier
        from .pdfsource import spoken_title
        title = pdf["newsletter"] + (f" — {spoken_title(pdf['title'])}" if pdf.get("title") else "")
        author = pdf.get("author") or author
        date = pdf.get("date") or date
    return {"title": title, "artist": author, "date": date, "source_sha256": source["source_sha256"]}


def run(eml: Path, until: str, do_deliver: bool, do_signal: bool, resume: bool = False) -> int:
    timings: dict[str, float] = {}
    t = time.time()
    episode = ingest(eml)
    timings["ingest"] = time.time() - t
    print(f"episode: {episode}", flush=True)
    steps = [("blocks", lambda: build_blocks(episode)),
             ("figures", lambda: (describe_figures(episode), render_review_markdown(episode))),
             ("plan", lambda: build_plan(episode)),
             ("edits", lambda: build_edits(episode)),
             ("script", lambda: build_script(episode))]
    for name, fn in steps:
        # --resume keeps reviewed text-side records (e.g. hand-corrected edits.json); script is always rebuilt.
        if resume and name != "script" and (episode / f"{name}.json").exists():
            print(f"[{name}] kept existing {name}.json", flush=True)
            continue
        t = time.time()
        fn()
        timings[name] = round(time.time() - t, 1)
        print(f"[{name}] done in {timings[name]}s", flush=True)
        if until == name:
            return 0

    # Per-newsletter narrator from its profile's "voice"; everything else keeps the default voice.
    voice = ((read_record(episode / "source.json", "source").get("pdf") or {}).get("voice"))
    env = dict(os.environ, EMAILTOPOD_VOICE=str(PIPELINE_ROOT / "voice" / voice)) if voice else None
    if voice:
        print(f"voice: {voice}", flush=True)
    t = time.time()
    start = subprocess.run([str(PIPELINE_ROOT / "services/start_gpu_services.sh")], capture_output=True, text=True, env=env)
    if start.returncode != 0:
        print(start.stderr[-2000:], file=sys.stderr)
        raise GateError(f"GPU services did not start (rc={start.returncode})")
    timings["services_start"] = round(time.time() - t, 1)
    try:
        t = time.time()
        Renderer(episode).run(progress=lambda m: print(f"[render] {m}", flush=True))
        timings["render"] = round(time.time() - t, 1)
    finally:
        subprocess.run([str(PIPELINE_ROOT / "services/stop_gpu_services.sh")])
    if until == "render":
        return 0

    for name, fn in (("master", lambda: build_master(episode, episode_tags(episode))), ("verify", lambda: verify(episode))):
        t = time.time()
        fn()
        timings[name] = round(time.time() - t, 1)
        print(f"[{name}] done in {timings[name]}s", flush=True)
        if until == name:
            break
    v = read_record(episode / "verification.json", "verification")
    print(f"verification: {'PASS' if v['passed'] else 'FAIL ' + str(v['failures'])}", flush=True)
    if v["passed"] and do_deliver and until not in ("master", "verify"):
        t = time.time()
        d = deliver(episode, send_signal=do_signal)
        timings["deliver"] = round(time.time() - t, 1)
        print(f"[deliver] {d['path']} signal={d['signal']}", flush=True)
    write_record(episode / "run-timings.json", "timings", {"stage_seconds": timings})
    return 0 if v["passed"] else 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="emailtopod")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("eml", type=Path)
    r.add_argument("--until", choices=STAGES, default="deliver")
    r.add_argument("--no-deliver", action="store_true")
    r.add_argument("--no-signal", action="store_true")
    r.add_argument("--resume", action="store_true", help="keep existing blocks/figures/plan/edits records")
    s = sub.add_parser("status")
    s.add_argument("episode", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        try:
            return run(a.eml, a.until, not a.no_deliver, not a.no_signal, a.resume)
        except GateError as e:
            print(f"GATE FAILED: {e}", file=sys.stderr)
            return 3
    for name in ("source", "blocks", "figures", "plan", "edits", "script", "render", "master", "verification", "delivery"):
        p = a.episode / f"{name}.json"
        print(f"{name:13s} {'yes' if p.exists() else '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
