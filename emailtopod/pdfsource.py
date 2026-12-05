"""PDF-attachment newsletters (since 2026-10-08): the PDF is the article, not the email body.

The PDF is turned into a synthesized HTML body so every later stage (blocks, figures, plan, script) runs
unchanged. Structure the plan must act on is tagged with data-role attributes:
  masthead    running header repeated on every page (logo banner, date / address / volume line)
  title       the issue's title heading (e.g. "Today's issue is titled, 'Example'.")
  fine-print  the small-type legal disclaimer
  logo        the masthead image (same xref on every page)

Text is extracted with PyMuPDF and cross-checked word by word against poppler's pdftotext. Neither is
trusted blindly: on the first newsletter issue tested, poppler silently turned "story" into "ARE" (the Courier fonts
have no Unicode map), while PyMuPDF read it correctly. Every disagreement is recorded for the report.
"""

from __future__ import annotations

import difflib
import html
import json
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF

from . import config
from .util import GateError

# Per-newsletter facts the PDF itself doesn't carry in readable form (the masthead is letter-spaced art).
# Loaded from EMAILTOPOD_PROFILES (examples/newsletter-profiles.example.json); "match" is a regex tried
# against the sender, attachment name and subject.
def _load_profiles() -> list[dict]:
    if not (config.PROFILES_FILE and config.PROFILES_FILE.exists()):
        return []
    return [{**p, "match": re.compile(p["match"], re.I)} for p in json.loads(config.PROFILES_FILE.read_text())]


PROFILES = _load_profiles()
GENERIC_TITLE_INTRO = "This issue is titled, {title}."
MONTHS = {m: i for i, m in enumerate(["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT",
                                       "NOV", "DEC"], 1)}


def profile_for(*hints: str) -> dict | None:
    for p in PROFILES:
        if any(h and p["match"].search(h) for h in hints):
            return p
    return None


def spoken_title(title: str) -> str:
    """'INHALE' -> 'Inhale' (all-caps is read letter by letter by some voices); 2-letter caps like AI stay."""
    if title.upper() != title:
        return title
    return " ".join(w if len(w) <= 2 else w.capitalize() for w in title.split())


def _rows(page: fitz.Page, skip: list[fitz.Rect]) -> list[dict]:
    """Visual text rows: justified lines arrive as one line per word at the same y, so merge by y."""
    rows: list[dict] = []
    for b in page.get_text("dict")["blocks"]:
        if b["type"] != 0 or any(fitz.Rect(b["bbox"]).intersects(r) for r in skip):
            continue
        for ln in b["lines"]:
            text = "".join(s["text"] for s in ln["spans"])
            x0, y0, x1, y1 = ln["bbox"]
            rows.append({"x0": x0, "y0": y0, "y1": y1, "text": text,
                         "size": max(s["size"] for s in ln["spans"])})
    rows.sort(key=lambda r: (round(r["y0"]), r["x0"]))
    merged: list[dict] = []
    for r in rows:
        m = next((m for m in merged if abs(m["y0"] - r["y0"]) < 1.5 and abs(m["x0"] - r["x0"]) < 260
                  and (m["x0"] < page.rect.width / 2) == (r["x0"] < page.rect.width / 2)), None)
        if m:
            m["parts"].append((r["x0"], r["text"]))
        else:
            merged.append({**r, "parts": [(r["x0"], r["text"])]})
    for m in merged:
        m["text"] = " ".join(t.strip() for _, t in sorted(m["parts"]) if t.strip())
    return merged


def _join(a: str, b: str) -> str:
    if not a:
        return b
    return a + b if a.endswith(("-", "—")) else f"{a} {b}"


def extract(pdf_bytes: bytes, filename: str = "", sender: str = "") -> dict:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    if doc.is_encrypted:
        raise GateError("PDF attachment is encrypted")
    if not "".join(p.get_text() for p in doc).strip():
        raise GateError("PDF attachment has no text layer (scanned?); refusing to narrate the email body instead")

    # Running header: a text block repeated on every page at the same place. Logo: an image xref on every page.
    pages_blocks = [[b for b in p.get_text("blocks") if b[6] == 0] for p in doc]
    sig = lambda b: (round(b[0]), round(b[1]), re.sub(r"\s+", " ", b[4]).strip())
    repeated = set.intersection(*[{sig(b) for b in bl} for bl in pages_blocks]) if len(doc) > 1 else set()
    xref_pages = Counter(x for p in doc for x in {i["xref"] for i in p.get_image_info(xrefs=True)})
    logo_xrefs = {x for x, n in xref_pages.items() if n == len(doc) > 1}

    sizes = Counter()
    for p in doc:
        for b in p.get_text("dict")["blocks"]:
            for ln in b.get("lines", []):
                for s in ln["spans"]:
                    sizes[round(s["size"], 1)] += len(s["text"].strip())
    body_size = sizes.most_common(1)[0][0]

    parts: list[str] = []          # synthesized HTML, in reading order
    images: list[dict] = []
    masthead_text = ""
    title = None
    article_words: list[str] = []
    para = ""                      # carried across columns AND pages: page 1 ends mid-sentence
    held: list[str] = []           # running header/logo met mid-paragraph, emitted once the paragraph ends

    def flush():
        nonlocal para
        if para.strip():
            parts.append(f"<p>{html.escape(para.strip())}</p>")
            article_words.extend(para.split())
        para = ""
        parts.extend(held)
        held.clear()

    def image_tag(xref: int, pno: int) -> str:
        if not any(im["xref"] == xref for im in images):
            pix = fitz.Pixmap(doc, xref)
            if pix.n - pix.alpha >= 4:  # CMYK -> RGB
                pix = fitz.Pixmap(fitz.csRGB, pix)
            images.append({"xref": xref, "cid": f"pdf-xref-{xref}@emailtopod", "data": pix.tobytes("png"),
                           "page": pno + 1, "logo": xref in logo_xrefs})
        role = ' data-role="logo"' if xref in logo_xrefs else ""
        return f'<img src="cid:pdf-xref-{xref}@emailtopod"{role} alt="">'

    for pno, page in enumerate(doc):
        mid = page.rect.width / 2
        header_rects = []
        for b in pages_blocks[pno]:
            if sig(b) in repeated:
                header_rects.append(fitz.Rect(b[:4]))
                txt = re.sub(r"\s+", " ", b[4]).strip()
                masthead_text = masthead_text or txt
                held.append(f'<div data-role="masthead">{html.escape(txt)}</div>')
        items = []  # (column, y, kind, payload); column -1 = full-width title, 2 = fine print
        for r in _rows(page, header_rects):
            if r["size"] < 0.8 * body_size:
                items.append((2, r["y0"], "fine", r["text"]))
            elif r["size"] > 1.2 * body_size and r["text"].strip():
                items.append((-1, r["y0"], "title", r["text"]))
            else:
                items.append((0 if r["x0"] < mid else 1, r["y0"], "row", r["text"]))
        seen_xrefs = set()
        for info in page.get_image_info(xrefs=True):
            x = info["xref"]
            if not x or x in seen_xrefs:
                continue
            seen_xrefs.add(x)
            if x in logo_xrefs:
                held.append(image_tag(x, pno))
                continue
            items.append((0 if info["bbox"][0] < mid else 1, info["bbox"][1], "image", x))
        items.sort(key=lambda i: (i[0], i[1]))
        if not para:
            flush()  # nothing to continue: emit this page's header now

        fine = ""
        for col, y, kind, payload in items:
            if kind == "title":
                flush()
                title = title or payload.strip()
                parts.append(f'<h1 data-role="title">{html.escape(payload.strip())}</h1>')
            elif kind == "fine":
                fine = _join(fine, payload.strip())
            elif kind == "image":
                flush()
                parts.append(image_tag(payload, pno))
            elif not payload.strip():
                flush()  # blank row = paragraph break
            else:
                # A new column/page continues the paragraph (the page-1/page-2 break falls mid-sentence).
                para = _join(para.strip(), payload.strip())
        if fine:
            flush()
            parts.append(f'<div data-role="fine-print">{html.escape(fine)}</div>')
    flush()

    # Cross-check against poppler, word level, over the article text only.
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "a.pdf"
        src.write_bytes(pdf_bytes)
        try:
            poppler = subprocess.run(["pdftotext", str(src), "-"], capture_output=True, text=True, timeout=120).stdout
        except (OSError, subprocess.TimeoutExpired) as e:
            poppler = None
            poppler_error = str(e)
    disagreements = []
    if poppler is not None:
        norm = lambda w: re.sub(r"[^\w$%]", "", w.lower().replace("’", "'"))
        ours = [norm(w) for w in article_words if norm(w)]
        theirs = [norm(w) for w in poppler.split() if norm(w)]
        sm = difflib.SequenceMatcher(None, ours, theirs, autojunk=False)
        for op, a0, a1, b0, b1 in sm.get_opcodes():
            # Long one-sided runs are layout order (masthead, disclaimer, tweet text poppler can't see);
            # short replacements/deletions inside the article are character-level disagreements.
            if op == "replace" and (a1 - a0) <= 4 and (b1 - b0) <= 4 or op == "delete" and (a1 - a0) <= 4:
                disagreements.append({"pymupdf": " ".join(ours[a0:a1]), "pdftotext": " ".join(theirs[b0:b1]),
                                      "context": " ".join(ours[max(0, a0 - 5):a1 + 5])})

    prof = profile_for(sender, filename, masthead_text)
    date = None
    m = re.search(r"\b(\d{1,2})(JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC)(\d{2})\b", masthead_text + " " + filename)
    if m:
        date = f"20{m.group(3)}-{MONTHS[m.group(2)]:02d}-{int(m.group(1)):02d}"
    vol = re.search(r"VOL\s*(\d+)\s*NO\s*(\d+)", masthead_text, re.I) or re.search(r"V(\d+)N(\d{1,3})", filename)
    intro = (prof["title_intro"] if prof else GENERIC_TITLE_INTRO).format(title=spoken_title(title)) if title else None
    return {
        "html": "<html><body>\n" + "\n".join(parts) + "\n</body></html>",
        "images": images,
        "meta": {"filename": filename, "pages": len(doc), "producer": doc.metadata.get("producer"),
                 "body_font_size": body_size, "masthead": masthead_text, "title": title,
                 "title_intro": intro, "newsletter": prof["name"] if prof else None,
                 "author": prof["author"] if prof else None, "date": date,
                 "voice": prof.get("voice") if prof else None,
                 "volume": f"Vol {vol.group(1)} No {vol.group(2)}" if vol else None,
                 "logo_xrefs": sorted(logo_xrefs), "article_words": len(article_words),
                 "extractor": f"PyMuPDF {fitz.VersionBind}, cross-checked with poppler pdftotext"},
        "disagreements": disagreements,
        "crosscheck_error": None if poppler is not None else poppler_error,
    }
