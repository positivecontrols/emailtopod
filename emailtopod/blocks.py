"""Stage 2: ordered source inventory (spec section 3).

Walks the canonical body in reading order and emits stable text / image / table blocks.
Words are collected once: only leaf block elements (no block-level descendants) yield text,
so a container and its child never both contribute. Executable/presentational HTML is ignored.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from .util import GateError, read_record, sha256_bytes, sha256_text, write_record

BLOCK_TAGS = {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre",
              "td", "th", "table", "tr", "ul", "ol", "section", "article", "header", "footer",
              "body", "hr", "dl", "dt", "dd", "center", "figure", "figcaption", "caption"}
SKIP_TAGS = {"script", "style", "head", "title", "meta", "link", "noscript", "template", "o:p", "xml"}
CONTEXT_CHARS = 280


def normalize_text(text: str) -> str:
    """Canonical prose: NFC, NBSP/zero-width removed, presentational whitespace collapsed."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace(" ", " ").replace("​", "").replace("﻿", "").replace("­", "")
    return re.sub(r"\s+", " ", text).strip()


def _is_data_table(table: Tag) -> bool:
    """A table whose cells are short text in a 2+ x 2+ grid, rather than an email layout table."""
    rows = [r for r in table.find_all("tr") if r.find_parent("table") is table]
    if len(rows) < 2:
        return False
    widths = set()
    for r in rows:
        cells = r.find_all(["td", "th"], recursive=False)
        if any(c.find(["table", "img", "p", "div"]) and c.find(["table", "img"]) for c in cells):
            return False
        widths.add(len(cells))
    return min(widths) >= 2 and len(widths) == 1


def _has_block_descendant(tag: Tag) -> bool:
    return any(isinstance(d, Tag) and d.name in BLOCK_TAGS for d in tag.descendants)


def build_blocks(episode: Path) -> list[dict]:
    source = read_record(episode / "source.json", "source")
    if source["canonical_body"] != "text/html":
        text = (episode / "source" / "body.txt").read_text(encoding="utf-8")
        paras = [normalize_text(p) for p in re.split(r"\n\s*\n", text)]
        raw_blocks = [{"kind": "text", "tag": "p", "text": p} for p in paras if p]
    else:
        html = (episode / "source" / "body.html").read_text(encoding="utf-8")
        soup = BeautifulSoup(html, "html.parser")
        for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
            c.extract()
        for t in soup.find_all(SKIP_TAGS):
            t.decompose()
        raw_blocks = []

        def emit_text(buf: list[str], tag: str, role: str | None = None):
            text = normalize_text("".join(buf))
            if text:
                raw_blocks.append({"kind": "text", "tag": tag, "text": text, **({"role": role} if role else {})})
            buf.clear()

        def img_block(d: Tag) -> dict:
            b = {"kind": "image", "tag": "img", "src": d.get("src", ""), "alt": normalize_text(d.get("alt", "")),
                 "width": d.get("width"), "height": d.get("height")}
            if d.get("data-role"):  # structure tagged by pdfsource (logo)
                b["role"] = d["data-role"]
            return b

        def walk(node: Tag):
            if node.name == "table" and _is_data_table(node):
                rows = []
                for r in node.find_all("tr"):
                    rows.append([normalize_text(c.get_text(" ")) for c in r.find_all(["td", "th"], recursive=False)])
                header = bool(node.find("th"))
                raw_blocks.append({"kind": "table", "tag": "table", "rows": rows, "header_row": header,
                                   "text": " | ".join(" ; ".join(r) for r in rows)})
                return
            if node.name in BLOCK_TAGS and not _has_block_descendant(node):
                # Leaf block: text and images in document order, split around images.
                buf: list[str] = []
                for d in node.descendants:
                    if isinstance(d, NavigableString) and not isinstance(d, Comment):
                        if not any(p.name in SKIP_TAGS for p in d.parents if isinstance(p, Tag)):
                            buf.append(str(d))
                    elif isinstance(d, Tag) and d.name == "br":
                        buf.append(" ")
                    elif isinstance(d, Tag) and d.name == "img":
                        emit_text(buf, node.name, node.get("data-role"))
                        raw_blocks.append(img_block(d))
                emit_text(buf, node.name, node.get("data-role"))
                return
            # Container: recurse into children, collecting stray inline text between blocks.
            buf = []
            for child in node.children:
                if isinstance(child, NavigableString):
                    if not isinstance(child, Comment):
                        buf.append(str(child))
                elif isinstance(child, Tag):
                    if child.name in BLOCK_TAGS:
                        emit_text(buf, node.name)
                        walk(child)
                    elif child.name == "img":
                        emit_text(buf, node.name)
                        raw_blocks.append(img_block(child))
                    elif child.name == "br":
                        buf.append(" ")
                    elif _has_block_descendant(child) or child.find("img"):
                        emit_text(buf, node.name)
                        walk(child)
                    else:
                        buf.append(child.get_text())
            emit_text(buf, node.name)

        walk(soup.body or soup)

    cid_map = source["cid_map"]
    blocks, seq = [], {"text": 0, "image": 0, "table": 0}
    for pos, b in enumerate(raw_blocks):
        seq[b["kind"]] += 1
        block = {"block_id": f"{b['kind']}-{seq[b['kind']]}", "position": pos, **b}
        if b["kind"] == "image":
            src = b["src"]
            if src.lower().startswith("cid:"):
                from .ingest import _norm_cid
                hit = cid_map.get(_norm_cid(src))
                block["asset_file"] = hit["file"] if hit else None
                block["content_hash"] = hit["sha256"] if hit else None
                block["resolved"] = bool(hit)
            else:
                block["asset_file"], block["content_hash"], block["resolved"] = None, None, False
                block["remote"] = bool(re.match(r"https?://", src, flags=re.I))
        else:
            block["content_hash"] = sha256_text(b["text"])
        blocks.append(block)

    for i, block in enumerate(blocks):
        before = " ".join(x.get("text", f"[{x['block_id']}]") for x in blocks[max(0, i - 1):i])
        after = " ".join(x.get("text", f"[{x['block_id']}]") for x in blocks[i + 1:i + 2])
        block["context"] = {"before": before[-CONTEXT_CHARS:], "after": after[:CONTEXT_CHARS]}

    # Duplicate-collection guard: identical long text blocks usually mean a container+child double count.
    seen: dict[str, str] = {}
    duplicates = []
    for b in blocks:
        if b["kind"] == "text" and len(b["text"]) > 80:
            if b["content_hash"] in seen:
                duplicates.append((seen[b["content_hash"]], b["block_id"]))
            seen.setdefault(b["content_hash"], b["block_id"])

    write_record(episode / "blocks.json", "blocks", {
        "source_sha256": source["source_sha256"],
        "extractor": "emailtopod.blocks v1 (bs4 html.parser, leaf-block walk)",
        "block_count": len(blocks),
        "possible_duplicate_blocks": duplicates,
        "blocks": blocks,
    })
    return blocks
