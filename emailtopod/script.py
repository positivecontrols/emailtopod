"""Stage 4b: three views from one validated plan, plus explicit synthesis chunks (spec sections 5-6).

  review/original.md   included original prose, unchanged (no pronunciation edits)
  review/narration.md  readable transcript; figure descriptions visibly marked
  script.json          clean synthesis text per block, and the ordered chunk list (<= ~600 chars,
                       sentence/paragraph boundaries, 250 ms pause only at block boundaries)
"""

from __future__ import annotations

import re
from pathlib import Path

from .plan import spoken_source, validate_plan
from .pronounce import apply_edits, validate_edits
from .util import GateError, read_record, sha256_text, write_record

CHUNKING_VERSION = "chunk-v1-600"
MAX_CHARS = 600
BOUNDARY_PAUSE_MS = 250
ABBREV = r"(?<!\be\.g)(?<!\bi\.e)(?<!\bDr)(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bSt)(?<!\bvs)(?<!\betc)(?<!\bNo)(?<!\bFig)"
SENTENCE_END = re.compile(ABBREV + r"(?<=[.!?…])[\"”’)]?\s+(?=[\"“‘(]?[A-Z0-9])")


def split_sentences(text: str) -> list[str]:
    parts, pos = [], 0
    for m in SENTENCE_END.finditer(text):
        parts.append(text[pos:m.end()].strip())
        pos = m.end()
    parts.append(text[pos:].strip())
    return [p for p in parts if p]


def chunk_block(text: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Greedy sentence packing; an over-long sentence is split at whitespace without losing words."""
    pieces = []
    for s in split_sentences(text):
        while len(s) > max_chars:
            cut = s.rfind(" ", 0, max_chars)
            cut = cut if cut > max_chars // 3 else s.find(" ", max_chars)
            if cut < 0:
                break
            pieces.append(s[:cut].strip())
            s = s[cut:].strip()
        pieces.append(s)
    chunks, cur = [], ""
    for p in pieces:
        if cur and len(cur) + 1 + len(p) > max_chars:
            chunks.append(cur)
            cur = p
        else:
            cur = f"{cur} {p}".strip()
    if cur:
        chunks.append(cur)
    return chunks


def build_script(episode: Path) -> dict:
    source = read_record(episode / "source.json", "source")
    blocks = read_record(episode / "blocks.json", "blocks")["blocks"]
    figures = {f["block_id"]: f for f in read_record(episode / "figures.json", "figures")["figures"]}
    plan = read_record(episode / "plan.json", "plan")
    edits = read_record(episode / "edits.json", "edits")

    # Gates: plan still matches the block sequence; edits still match their source spans.
    if plan["source_sha256"] != source["source_sha256"] or edits["source_sha256"] != source["source_sha256"]:
        raise GateError("plan/edits were built from a different source")
    validate_plan(plan, blocks, figures)
    by_id = {b["block_id"]: b for b in blocks}
    included = [d for d in plan["decisions"] if d["action"] == "include"]
    texts = {d["block_id"]: spoken_source(d, by_id[d["block_id"]]) for d in included}
    validate_edits(edits["edits"], texts)

    per_block, chunks = [], []
    original_md = ["---", "title: Original prose (included blocks, unedited)", f"description: {episode.name}", "---", ""]
    narration_md = ["---", "title: Narration transcript", f"description: {episode.name}", "---", ""]
    for d in included:
        bid = d["block_id"]
        block_edits = [e for e in edits["edits"] if e["block_id"] == bid]
        spoken = apply_edits(texts[bid], block_edits)
        if not spoken:
            raise GateError(f"{bid}: empty synthesis text after edits")
        per_block.append({"block_id": bid, "kind": d["kind"], "source_text": texts[bid], "synthesis_text": spoken,
                          "edit_count": len(block_edits)})
        if d["kind"] == "image":
            narration_md += [f"> **[Figure description — {bid}, added]** {texts[bid]}", ""]
        elif d.get("spoken_text"):
            original_md += [f"# {by_id[bid]['text']}", ""]
            narration_md += [f"> **[Title, read with intro — {bid}]** {texts[bid]}", ""]
        else:
            original_md += [texts[bid], ""]
            narration_md += [texts[bid], ""]
        block_chunks = chunk_block(spoken)
        if " ".join(block_chunks).split() != spoken.split():
            raise GateError(f"{bid}: chunking lost or reordered words")
        for i, c in enumerate(block_chunks):
            chunks.append({"chunk_id": f"c{len(chunks) + 1:04d}", "block_id": bid, "index_in_block": i,
                           "text": c, "text_sha256": sha256_text(c),
                           "pause_after_ms": BOUNDARY_PAUSE_MS if i == len(block_chunks) - 1 else 0})
    chunks[-1]["pause_after_ms"] = 0

    (episode / "review").mkdir(exist_ok=True)
    (episode / "review" / "original.md").write_text("\n".join(original_md), encoding="utf-8")
    (episode / "review" / "narration.md").write_text("\n".join(narration_md), encoding="utf-8")
    fingerprint = sha256_text("|".join([source["source_sha256"], CHUNKING_VERSION] + [c["text_sha256"] for c in chunks]))
    record = {"source_sha256": source["source_sha256"], "chunking_version": CHUNKING_VERSION,
              "max_chars": MAX_CHARS, "boundary_pause_ms": BOUNDARY_PAUSE_MS,
              "episode_fingerprint": fingerprint, "blocks": per_block, "chunks": chunks,
              "total_chars": sum(len(c["text"]) for c in chunks),
              "total_words": sum(len(c["text"].split()) for c in chunks)}
    write_record(episode / "script.json", "script", record)
    return record
