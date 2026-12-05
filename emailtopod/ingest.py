"""Stage 1: preserve the original EML and parse it (spec section 2).

Produces, inside the episode directory:
  source/original.eml   immutable byte-for-byte copy
  source/body.html      the selected canonical body (decoded)
  source/body.txt       the plain-text alternative, retained but not narrated
  assets/img-NNN.<ext>  inline images under generated safe names
  source.json           identity, headers, body choice, asset inventory, unresolved refs
"""

from __future__ import annotations

import email
import email.policy
import mimetypes
import re
import shutil
from email.message import EmailMessage
from pathlib import Path
from urllib.parse import unquote

from .util import (EPISODES_ROOT, GateError, atomic_write_bytes, atomic_write_text,
                   read_record, sha256_bytes, sha256_file, write_record)

SAFE_EXT = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif", "image/webp": ".webp"}


def _norm_cid(cid: str) -> str:
    """Canonical Content-ID: unescaped, no angle brackets, case-insensitive."""
    cid = unquote(cid.strip())
    if cid.lower().startswith("cid:"):
        cid = cid[4:]
    return cid.strip().strip("<>").strip().lower()


def _slug(text: str, limit: int = 40) -> str:
    text = re.sub(r"^\s*((fw|fwd|re|pod)\s*:\s*|\[external\]\s*)+", "", text, flags=re.I)
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (slug[:limit].rstrip("-")) or "untitled"


def _header(msg: EmailMessage, name: str) -> str | None:
    value = msg.get(name)
    return str(value) if value is not None else None


def ingest(eml_path: Path, episodes_root: Path = EPISODES_ROOT) -> Path:
    raw = eml_path.read_bytes()
    source_hash = sha256_bytes(raw)
    msg = email.message_from_bytes(raw, policy=email.policy.default)

    headers = {h: _header(msg, h) for h in ("From", "To", "Subject", "Date", "Message-ID")}
    date_part = "undated"
    if msg.get("Date") is not None:
        try:
            date_part = msg["Date"].datetime.strftime("%Y-%m-%d")
        except (AttributeError, ValueError, TypeError):
            pass
    episode = episodes_root / f"{date_part}_{_slug(headers['Subject'] or '')}_{source_hash[:10]}"

    # Idempotent: a completed ingest of the same bytes is reused, never overwritten.
    record_path = episode / "source.json"
    if record_path.exists():
        existing = read_record(record_path, "source")
        if existing["source_sha256"] != source_hash:
            raise GateError(f"{episode} already holds a different source")
        return episode

    decode_problems: list[str] = []
    html_parts, text_parts, images, pdfs = [], [], [], []
    for part in msg.walk():
        if part.is_multipart():
            continue
        ctype = part.get_content_type()
        disposition = part.get_content_disposition()
        if ctype == "message/rfc822":
            decode_problems.append("attached message/rfc822 present; not narrated")
            continue
        if ctype == "text/html" and disposition != "attachment":
            html_parts.append(part)
        elif ctype == "text/plain" and disposition != "attachment":
            text_parts.append(part)
        elif part.get_content_maintype() == "image":
            images.append(part)
        elif ctype == "application/pdf" or (part.get_filename() or "").lower().endswith(".pdf"):
            pdfs.append(part)

    def _decode(part) -> str:
        try:
            return part.get_content()
        except (LookupError, UnicodeDecodeError) as e:
            decode_problems.append(f"{part.get_content_type()}: {e}; decoded with replacement")
            payload = part.get_payload(decode=True) or b""
            return payload.decode(part.get_content_charset() or "utf-8", errors="replace")

    if len(html_parts) > 1:
        decode_problems.append(f"{len(html_parts)} text/html parts; using the first")
    body_html = _decode(html_parts[0]) if html_parts else None
    body_text = _decode(text_parts[0]) if text_parts else None
    if body_html is None and body_text is None and not pdfs:
        raise GateError("no usable text/html or text/plain body")

    # A PDF attachment IS the article (PDF newsletters): narrate it, keep the email body only for the record.
    # Before 2026-10-09 PDFs were dropped silently and the episode would have narrated just the cover email.
    pdf = None
    if len(pdfs) > 1:
        raise GateError(f"{len(pdfs)} PDF attachments; expected one article PDF")
    if pdfs:
        from .pdfsource import extract
        pdf_bytes = pdfs[0].get_payload(decode=True) or b""
        pdf = extract(pdf_bytes, filename=pdfs[0].get_filename() or "", sender=headers["From"] or "")
        email_html, email_text = body_html, body_text
        body_html, body_text = pdf["html"], None

    (episode / "source").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(eml_path, episode / "source" / "original.eml")
    if sha256_file(episode / "source" / "original.eml") != source_hash:
        raise GateError("archived EML copy does not match source hash")
    if body_html is not None:
        atomic_write_text(episode / "source" / "body.html", body_html)
    if body_text is not None:
        atomic_write_text(episode / "source" / "body.txt", body_text)
    if pdf is not None:
        atomic_write_bytes(episode / "source" / "attachment.pdf", pdf_bytes)
        if email_html is not None:
            atomic_write_text(episode / "source" / "email-body.html", email_html)
        if email_text is not None:
            atomic_write_text(episode / "source" / "email-body.txt", email_text)

    # Inline image inventory under generated names; attachment filenames are never used as paths.
    assets, by_cid, conflicts = [], {}, []
    for idx, part in enumerate(images, start=1):
        data = part.get_payload(decode=True) or b""
        ctype = part.get_content_type()
        ext = SAFE_EXT.get(ctype) or mimetypes.guess_extension(ctype) or ".bin"
        name = f"img-{idx:03d}{ext}"
        digest = sha256_bytes(data)
        cid = _norm_cid(part["Content-ID"]) if part["Content-ID"] else None
        if cid:
            if cid in by_cid and by_cid[cid]["sha256"] != digest:
                conflicts.append(cid)
            by_cid.setdefault(cid, {"file": name, "sha256": digest})
        atomic_write_bytes(episode / "assets" / name, data)
        assets.append({"file": name, "content_id": cid, "original_name": part.get_filename(),
                       "media_type": ctype, "bytes": len(data), "sha256": digest,
                       "disposition": part.get_content_disposition()})
    if pdf is not None:  # PDF images enter the same inventory, addressed by synthetic Content-IDs
        for im in pdf["images"]:
            name = f"pdf-xref-{im['xref']}.png"
            digest = sha256_bytes(im["data"])
            by_cid[_norm_cid(im["cid"])] = {"file": name, "sha256": digest}
            atomic_write_bytes(episode / "assets" / name, im["data"])
            assets.append({"file": name, "content_id": _norm_cid(im["cid"]), "original_name": None,
                           "media_type": "image/png", "bytes": len(im["data"]), "sha256": digest,
                           "disposition": "pdf-embedded", "pdf_page": im["page"], "pdf_logo": im["logo"]})
    if conflicts:
        raise GateError(f"conflicting bytes for Content-ID(s): {conflicts}")

    # Resolve references in the chosen body; inventory (never fetch) remote images.
    cid_refs, unresolved, remote = [], [], []
    if body_html is not None:
        for src in re.findall(r"""<img\b[^>]*?\bsrc\s*=\s*["']([^"']+)["']""", body_html, flags=re.I):
            if src.lower().startswith("cid:"):
                cid = _norm_cid(src)
                cid_refs.append(cid)
                if cid not in by_cid:
                    unresolved.append(src)
            elif re.match(r"https?://", src, flags=re.I):
                remote.append(src)
            else:
                unresolved.append(src)
    referenced = set(cid_refs)
    unreferenced = [a["file"] for a in assets if a["content_id"] not in referenced]

    write_record(record_path, "source", {
        "source_sha256": source_hash,
        "source_file": "source/original.eml",
        "source_bytes": len(raw),
        "original_path": str(eml_path),
        "headers": headers,
        "canonical_body": "text/html" if body_html is not None else "text/plain",
        "article_source": "application/pdf" if pdf is not None else "email-body",
        "pdf": None if pdf is None else {"file": "source/attachment.pdf", "sha256": sha256_bytes(pdf_bytes),
                                         **pdf["meta"], "extraction_disagreements": pdf["disagreements"],
                                         "crosscheck_error": pdf["crosscheck_error"]},
        "retained_alternatives": [p for p, v in (("text/html", body_html), ("text/plain", body_text)) if v is not None],
        "decode_problems": decode_problems,
        "assets": assets,
        "cid_map": by_cid,
        "unresolved_references": unresolved,
        "remote_images_not_fetched": remote,
        "unreferenced_assets": unreferenced,
    })
    return episode
