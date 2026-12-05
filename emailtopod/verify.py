"""Stage 10: verify the final files and write the report (spec section 10).

Everything is measured on the actual output files. The report keeps four things apart: technical
integrity, source coverage, automated content screening, and human listening (which automation
cannot claim). Rule: unresolved content flags do not block delivery; they are listed with
episode timestamps instead.
"""

from __future__ import annotations

from pathlib import Path

from .master import SIZE_LIMIT, ffprobe, full_decode_ok, measure_loudness
from .plan import validate_plan
from .util import GateError, read_record, sha256_file, write_record


def _ts(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}:{s:02d}"


def verify(episode: Path) -> dict:
    source = read_record(episode / "source.json", "source")
    blocks = read_record(episode / "blocks.json", "blocks")["blocks"]
    figures = {f["block_id"]: f for f in read_record(episode / "figures.json", "figures")["figures"]}
    plan = read_record(episode / "plan.json", "plan")
    edits = read_record(episode / "edits.json", "edits")
    script = read_record(episode / "script.json", "script")
    render = read_record(episode / "render.json", "render")
    master = read_record(episode / "master.json", "master")

    checks, failures = {}, []

    def check(name: str, ok: bool, detail=None):
        checks[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            failures.append(name)

    # Source coverage
    check("source_hash", sha256_file(episode / "source" / "original.eml") == source["source_sha256"])
    check("records_share_source", len({source["source_sha256"], plan["source_sha256"], edits["source_sha256"],
                                       script["source_sha256"], render["source_sha256"], master["source_sha256"]}) == 1)
    try:
        validate_plan(plan, blocks, figures)
        check("plan_matches_blocks", True)
    except GateError as e:
        check("plan_matches_blocks", False, str(e))
    included_images = [d for d in plan["decisions"] if d["kind"] == "image" and d["action"] == "include"]
    check("figures_grounded", all(d["visual_review"]["asset_hash"] == figures[d["block_id"]]["asset_hash"]
                                  for d in included_images), f"{len(included_images)} figures described")
    unavailable = [f["block_id"] for f in figures.values() if f["status"] not in ("described", "skipped")]  # skipped = logo
    failed_figures = [f["block_id"] for f in figures.values() if f["status"] == "failed"]

    # Render completeness
    check("render_complete", render["complete"] and len(render["chunks"]) == len(script["chunks"]))
    check("render_matches_script", render["episode_fingerprint"] == script["episode_fingerprint"]
          and [c["chunk_id"] for c in render["chunks"]] == [c["chunk_id"] for c in script["chunks"]])
    bad_audio = [c["chunk_id"] for c in render["chunks"] if sha256_file(episode / c["wav"]) != c["audio_sha256"]]
    check("chunk_audio_hashes", not bad_audio, bad_audio)

    # Technical integrity of the final files
    m = master["master"]
    check("master_hash", sha256_file(episode / m["file"]) == m["sha256"])
    files = {}
    for key in ("standard_mp3", "compact_mp3"):
        rec = master[key]
        path = episode / rec["file"]
        ok, err = full_decode_ok(path)
        info = ffprobe(path)
        loud = measure_loudness(path)
        files[key] = {**info, **loud, "sha256": sha256_file(path)}
        check(f"{key}_decodes", ok, err)
        check(f"{key}_format", info["codec"] == "mp3" and info["sample_rate"] == 24000 and info["channels"] == 1, info)
        check(f"{key}_duration", abs(info["duration_s"] - master["duration_s"]) <= 0.2,
              f"{info['duration_s']:.2f} vs master {master['duration_s']:.2f}")
        check(f"{key}_hash", files[key]["sha256"] == rec["sha256"])
        check(f"{key}_from_current_master", rec["encoded_from_master_sha256"] == m["sha256"])
        check(f"{key}_true_peak", loud["true_peak_dbtp"] <= -1.0, loud)
    check("compact_under_limit", 0 < files["compact_mp3"]["bytes"] < SIZE_LIMIT,
          f"{files['compact_mp3']['bytes']} bytes (limit strictly below {SIZE_LIMIT})")

    # Automated content screening (delivery is not blocked by unresolved flags, by design)
    t, starts = 0.0, {}
    for c in render["chunks"]:
        starts[c["chunk_id"]] = t
        t += c["duration_s"] + c["pause_after_ms"] / 1000
    unresolved = [{"chunk_id": c["chunk_id"], "at": _ts(starts[c["chunk_id"]]), "items": c["unresolved"]}
                  for c in render["chunks"] if c["unresolved"]]
    resolved = sum(len(c["resolved_flags"]) for c in render["chunks"])
    retakes = sum(c["takes"] - 1 for c in render["chunks"])

    result = {"passed": not failures, "failures": failures, "checks": checks, "files": files,
              "screening": {"chunks": len(render["chunks"]), "resolved_flags": resolved,
                            "retakes": retakes, "discarded_takes": render.get("discarded_takes"),
                            "unresolved": unresolved},
              "unavailable_figures": unavailable, "failed_figures": failed_figures, "human_listening": "none recorded"}
    write_record(episode / "verification.json", "verification", result)
    write_report(episode, source, plan, edits, script, render, master, result)
    return result


def write_report(episode, source, plan, edits, script, render, master, result) -> Path:
    excluded = [d for d in plan["decisions"] if d["action"] == "exclude"]
    c = master["compact_mp3"]
    lines = [
        "---", f"title: Episode report — {master['tags']['title']}",
        f"description: Verification report for {episode.name}", "---", "",
        f"**Verdict:** {'PASS' if result['passed'] else 'FAIL: ' + ', '.join(result['failures'])}",
        f"**Duration:** {master['duration_s'] / 60:.1f} min · **Compact MP3:** {c['bytes']:,} bytes at {c['kbps']} kbps",
        "", "## Source coverage",
        f"- Source: `{source['headers'].get('Subject')}` ({source['headers'].get('Date')}), sha256 `{source['source_sha256'][:16]}…`",
        f"- {len(plan['decisions'])} blocks: {sum(d['action'] == 'include' for d in plan['decisions'])} narrated, {len(excluded)} excluded",
        f"- Figures described: {sum(d['kind'] == 'image' and d['action'] == 'include' for d in plan['decisions'])}"
        + (f"; unavailable: {result['unavailable_figures']}" if result["unavailable_figures"] else ""),
        f"- Pronunciation edits: {len(edits['edits'])} (rejected proposals: {len(edits['rejected_proposals'])})"
        + (f"; ⚠️ model proposals unavailable, rules only ({edits['model_proposals_error']})"
           if edits.get("model_proposals_error") else ""),
        ]
    pdf = source.get("pdf")
    if pdf:
        lines.append(f"- Article from PDF attachment `{pdf['filename']}` ({pdf['pages']} pages, {pdf['article_words']} words; "
                     f"{pdf['extractor']}); the cover email body was not narrated")
        for dis in pdf.get("extraction_disagreements") or []:
            lines.append(f"  - ⚠️ extractors disagree: narrated '{dis['pymupdf']}', pdftotext read '{dis['pdftotext']}' "
                         f"(…{dis['context']}…)")
        if pdf.get("crosscheck_error"):
            lines.append(f"  - ⚠️ pdftotext cross-check unavailable: {pdf['crosscheck_error']}")
    titled = [d for d in plan["decisions"] if d.get("spoken_text")]
    if titled:
        lines.append(f"- Title read with an intro (2026-10-09; spec deviation): \"{titled[0]['spoken_text']}\"")
    lines += ["", "Excluded blocks:"]
    lines += [f"- `{d['block_id']}` {d.get('category', '')}: {d['reason']}" + (" ⚠️ " + d["needs_review"] if d.get("needs_review") else "")
              for d in excluded]
    s = result["screening"]
    lines += ["", "## Automated content screening (Whisper large-v3-turbo; Parakeet TDT 0.6B v3 on disagreements)",
              f"- {s['chunks']} chunks; {s['resolved_flags']} flags resolved with evidence; {s['retakes']} retakes",
              f"- Unresolved: {sum(len(u['items']) for u in s['unresolved'])}"]
    for u in s["unresolved"]:
        for item in u["items"]:
            lines.append(f"  - at ~{u['at']} ({u['chunk_id']}): " + (item if isinstance(item, str) else
                         f"{item['kind']}: expected '{item['expected']}', heard '{item['heard']}' / '{item.get('parakeet_heard')}'"
                         f" — {item.get('explanation', '')}"))
    loud = master["loudness"]
    lines += ["", "## Technical integrity",
              f"- Master: 24 kHz mono 24-bit WAV, {loud['master']['integrated_lufs']} LUFS, true peak {loud['master']['true_peak_dbtp']} dBTP"
              f" (two-pass loudnorm, {loud.get('normalization_type')} normalisation)"]
    for k, f in result["files"].items():
        lines.append(f"- {k}: {f['codec']} {f['sample_rate']} Hz {f['channels']} ch, {f['duration_s']:.1f} s, {f['bytes']:,} bytes, "
                     f"{f['integrated_lufs']} LUFS, TP {f['true_peak_dbtp']} dBTP")
    lines += [f"- Checks: {sum(v['ok'] for v in result['checks'].values())}/{len(result['checks'])} passed",
              "", "## Effort",
              f"- Synthesis {render['timers'].get('synthesis_s')} s, repairs {render['timers'].get('repair_synthesis_s')} s, "
              f"Whisper {render['timers'].get('whisper_s')} s, Parakeet {render['timers'].get('parakeet_s')} s, "
              f"judge {render['timers'].get('judge_s')} s (component timers, not end-to-end time)",
              "", "## Human listening", "- None recorded. Automated recognition cannot prove pronunciation or voice quality."]
    path = episode / "review" / "report.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
