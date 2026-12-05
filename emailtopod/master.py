"""Stage 9: assemble the master and encode both MP3s (spec section 9).

Loudness: two-pass ffmpeg loudnorm over the whole assembled recording, as the spec says: pass 1 measures,
pass 2 applies I=-19 LUFS / TP=-1.5 dBTP with the measured values (linear gain when it can meet both
targets, otherwise loudnorm's true-peak limiting; which one happened is recorded). A gain-only version was
tried first and left Breeze's peaky speech ~3 dB short of target (-22 LUFS) for car listening. Outputs are written to
temporary names and promoted only after they decode, so a failed encode leaves earlier files intact.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

from .util import GateError, read_record, sha256_file, write_record

TARGET_LUFS, TP_CEILING = -19.0, -1.5
SR = 24000
STANDARD_KBPS = 128
COMPACT_LADDER = [128, 112, 96, 80, 64, 56, 48, 40, 32, 24, 16, 8]
SIZE_LIMIT = 25_000_000
SIZE_HEADROOM = 64_000


def measure_loudness(path: Path) -> dict:
    """Integrated loudness and true peak of the actual file (decoded), via ffmpeg ebur128."""
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-af", "ebur128=peak=true",
                        "-f", "null", "-"], capture_output=True, text=True)
    summary = p.stderr[p.stderr.rfind("Summary:"):]
    i = re.search(r"I:\s+(-?[\d.]+) LUFS", summary)
    tp = re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", summary)
    lra = re.search(r"LRA:\s+(-?[\d.]+) LU", summary)
    if not i or not tp:
        raise GateError(f"could not measure loudness of {path}")
    return {"integrated_lufs": float(i.group(1)), "true_peak_dbtp": float(tp.group(1)),
            "lra_lu": float(lra.group(1)) if lra else None}


def ffprobe(path: Path) -> dict:
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "stream=codec_name,sample_rate,channels,bits_per_raw_sample:format=duration,size,bit_rate",
                        "-of", "json", str(path)], capture_output=True, text=True, check=True)
    d = json.loads(p.stdout)
    s, f = d["streams"][0], d["format"]
    return {"codec": s["codec_name"], "sample_rate": int(s["sample_rate"]), "channels": int(s["channels"]),
            "duration_s": float(f["duration"]), "bytes": int(f["size"]), "bit_rate": int(f.get("bit_rate", 0))}


def full_decode_ok(path: Path) -> tuple[bool, str]:
    p = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(path), "-f", "null", "-"],
                       capture_output=True, text=True)
    return p.returncode == 0 and not p.stderr.strip(), p.stderr.strip()[:500]


def build_master(episode: Path, tags: dict) -> dict:
    render = read_record(episode / "render.json", "render")
    script = read_record(episode / "script.json", "script")
    if not render["complete"]:
        raise GateError("render is not complete")
    if render["episode_fingerprint"] != script["episode_fingerprint"]:
        raise GateError("render does not correspond to the current script")
    if [c["chunk_id"] for c in render["chunks"]] != [c["chunk_id"] for c in script["chunks"]]:
        raise GateError("rendered chunk order does not match the script")

    parts, expected = [], 0
    for c in render["chunks"]:
        wav = episode / c["wav"]
        if sha256_file(wav) != c["audio_sha256"]:
            raise GateError(f"{c['chunk_id']}: audio hash mismatch (corrupted or replaced take)")
        a, sr = sf.read(wav, dtype="float32")
        if sr != SR or a.ndim != 1 or a.size != c["samples"]:
            raise GateError(f"{c['chunk_id']}: unexpected format sr={sr} shape={a.shape}")
        parts.append(a)
        pause = int(SR * c["pause_after_ms"] / 1000)
        if pause:
            parts.append(np.zeros(pause, np.float32))
        expected += c["samples"] + pause
    audio = np.concatenate(parts)
    if audio.size != expected:
        raise GateError(f"assembled {audio.size} samples, expected {expected}")

    out = episode / "output"
    out.mkdir(exist_ok=True)
    assembled = out / ".assembled.float.wav"
    sf.write(assembled, audio, SR, subtype="FLOAT")
    before = measure_loudness(assembled)
    target = f"I={TARGET_LUFS}:TP={TP_CEILING}:LRA=11"
    p1 = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(assembled), "-af",
                         f"loudnorm={target}:print_format=json", "-f", "null", "-"], capture_output=True, text=True)
    m1 = json.loads(p1.stderr[p1.stderr.rfind("{"):p1.stderr.rfind("}") + 1])
    master_tmp, master = out / ".master.part.wav", out / "master.wav"
    p2 = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-y", "-i", str(assembled), "-af",
                         f"loudnorm={target}:measured_I={m1['input_i']}:measured_TP={m1['input_tp']}:"
                         f"measured_LRA={m1['input_lra']}:measured_thresh={m1['input_thresh']}:"
                         f"offset={m1['target_offset']}:linear=true:print_format=json",
                         "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s24le", str(master_tmp)],
                        capture_output=True, text=True, check=True)
    m2 = json.loads(p2.stderr[p2.stderr.rfind("{"):p2.stderr.rfind("}") + 1])
    gain, limited = None, m2.get("normalization_type") != "linear"
    ok, err = full_decode_ok(master_tmp)
    if not ok:
        raise GateError(f"master failed to decode: {err}")
    os.replace(master_tmp, master)
    assembled.unlink()
    master_info = ffprobe(master)
    master_loud = measure_loudness(master)
    duration = expected / SR

    meta = ["-metadata", f"title={tags['title']}", "-metadata", f"artist={tags['artist']}",
            "-metadata", "album=Email to Podcast", "-metadata", f"date={tags['date']}",
            "-metadata", f"comment=source sha256 {tags['source_sha256'][:16]}; Breeze-TTS-2 local narration",
            "-id3v2_version", "3"]

    def encode(kbps: int, dest: Path) -> dict:
        tmp = dest.with_name("." + dest.name + ".part.mp3")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(master), "-ar", str(SR), "-ac", "1",
                        "-c:a", "libmp3lame", "-b:a", f"{kbps}k", *meta, str(tmp)], check=True)
        ok, err = full_decode_ok(tmp)
        if not ok:
            tmp.unlink(missing_ok=True)
            raise GateError(f"{dest.name}: encode does not decode cleanly: {err}")
        return {"tmp": tmp, "bytes": tmp.stat().st_size}

    std = encode(STANDARD_KBPS, out / "standard.mp3")
    os.replace(std["tmp"], out / "standard.mp3")

    compact, tried = None, []
    for kbps in COMPACT_LADDER:
        estimate = duration * kbps * 1000 / 8
        if estimate + SIZE_HEADROOM >= SIZE_LIMIT:
            tried.append({"kbps": kbps, "estimate": int(estimate), "skipped": "estimate over limit"})
            continue
        e = encode(kbps, out / "compact.mp3")
        tried.append({"kbps": kbps, "estimate": int(estimate), "actual_bytes": e["bytes"]})
        if e["bytes"] < SIZE_LIMIT:
            os.replace(e["tmp"], out / "compact.mp3")
            compact = {"kbps": kbps, "bytes": e["bytes"]}
            break
        e["tmp"].unlink()
    if compact is None:
        raise GateError(f"no supported bitrate fits under {SIZE_LIMIT} bytes for {duration:.0f} s; tried {tried}")

    record = {"source_sha256": render["source_sha256"], "episode_fingerprint": render["episode_fingerprint"],
              "expected_samples": expected, "duration_s": duration,
              "loudness": {"target_lufs": TARGET_LUFS, "true_peak_ceiling_dbtp": TP_CEILING,
                           "assembled": before, "method": "ffmpeg loudnorm two-pass",
                           "pass1": m1, "normalization_type": m2.get("normalization_type"),
                           "peak_limited_gain": limited,
                           "master": master_loud},
              "master": {"file": "output/master.wav", "sha256": sha256_file(master), **master_info},
              "standard_mp3": {"file": "output/standard.mp3", "kbps": STANDARD_KBPS, "sha256": sha256_file(out / "standard.mp3"),
                               "encoded_from_master_sha256": sha256_file(master)},
              "compact_mp3": {"file": "output/compact.mp3", **compact, "sha256": sha256_file(out / "compact.mp3"),
                              "encoded_from_master_sha256": sha256_file(master), "bitrate_trials": tried},
              "tags": tags}
    write_record(episode / "master.json", "master", record)
    return record
