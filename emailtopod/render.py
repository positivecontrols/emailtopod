"""Stages 5-8: synthesize, screen, resolve flags, retake (spec sections 6-8).

Drives the per-episode GPU services (Breeze+Whisper :7861, Parakeet :7862). One renderer per episode
(flock). Every chunk take is cached under a key covering its exact text, model/runtime identity, voice
hashes, synthesis settings, seed and chunking version; reuse requires the key AND the audio hash to match.
render.json is rewritten atomically after every chunk, so an interrupted run resumes from verified chunks.

Flag resolution, per take:
  1. Whisper (never shown the script) vs the chunk text, after equal-form normalisation (compare.py).
  2. If Whisper flags anything, Parakeet gives an independent second opinion on the same audio.
     A flag where Parakeet heard the expected words is resolved as a Whisper mishearing (evidence kept).
  3. Flags both recognisers share go to the local LLM as judge: 'acceptable' (equivalent spoken form,
     recogniser artefact) or 'fault' (omitted, added, repeated or wrong speech).
  4. A fault, or a technical failure (silent, non-finite, capped, implausible length), triggers a retake
     with a documented new seed, up to MAX_RETAKES. Rule: after that, deliver the best take with the
     unresolved spots listed in the report.
"""

from __future__ import annotations

import fcntl
import json
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from .compare import diff_flags, spans_overlap
from .figures import VLLM_MODEL, _parse_json, _post
from .util import GateError, read_record, sha256_file, sha256_text, write_record

BREEZE = "http://127.0.0.1:7861"
PARAKEET = "http://127.0.0.1:7862"
BASE_SEED = 42
RETAKE_SEED_STEP = 1000  # retake n uses seed 42 + n*1000 (documented, reproducible)
MAX_RETAKES = 3
MIN_CPS, MAX_CPS = 7.0, 28.0  # plausible characters per second of narration
MIN_RMS = 0.003

JUDGE_SYSTEM = (
    "You judge speech-recognition disagreements for an audiobook narration. For each item you get the words the "
    "narrator was supposed to say, what recogniser A heard and what recogniser B heard. Neither recogniser was "
    "shown the script. Decide per item: 'acceptable' if the audio very likely says the expected words or an "
    "equivalent spoken form (number or acronym read differently, homophone, a recogniser artefact such as a "
    "misheard proper noun that both recognisers struggle with), or 'fault' if the narrator likely omitted, added, "
    "repeated, garbled or substituted words. Return ONLY JSON: {\"verdicts\": [{\"id\": n, \"verdict\": "
    "\"acceptable\"|\"fault\", \"explanation\": \"...\"}]}"
)


def _post_json(url: str, body: dict, timeout: int = 1200) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def _get(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read())


@contextmanager
def episode_lock(episode: Path):
    f = open(episode / ".render.lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise GateError(f"another renderer holds {episode}/.render.lock")
    try:
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


def synth_identity() -> dict:
    """Everything about the synthesis side that must match for a cached take to be reused."""
    h = _get(BREEZE + "/health")
    return {k: h[k] for k in ("breeze_model", "breeze_code", "versions", "synthesis", "fast_profile_sha256", "voice")}


def technical_problems(meta: dict, text: str) -> list[str]:
    problems = []
    if meta["samples"] == 0:
        problems.append("empty audio")
    if not meta["finite"]:
        problems.append("non-finite samples")
    if meta["rms"] < MIN_RMS:
        problems.append(f"effectively silent (rms {meta['rms']:.4f})")
    if meta["sample_rate"] != 24000:
        problems.append(f"wrong sample rate {meta['sample_rate']}")
    if meta["hit_generation_cap"]:
        problems.append("hit generation cap")
    if meta["duration_s"] > 0:
        cps = len(text) / meta["duration_s"]
        if not (MIN_CPS <= cps <= MAX_CPS):
            problems.append(f"implausible pace {cps:.1f} chars/s")
    return problems


def judge(items: list[dict]) -> dict[int, dict]:
    if not items:
        return {}
    listing = "\n".join(f"[{i}] expected: \"{x['expected']}\" | A heard: \"{x['whisper']}\" | B heard: \"{x['parakeet']}\""
                        f" | context: \"{x['context']}\"" for i, x in enumerate(items))
    # A judge failure must not stop the episode: after 3 attempts, missing verdicts count as faults (-> retake).
    for _ in range(3):
        try:
            # Reasoning off: with it on, the judge could spend its whole budget thinking and return nothing,
            # which counts as a fault and forced three needless retakes on 2026-09-29.
            resp = _post({"model": VLLM_MODEL, "temperature": 0.0, "max_tokens": 3000,
                          "chat_template_kwargs": {"enable_thinking": False},
                          "messages": [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": listing}]})
            out = _parse_json(resp["choices"][0]["message"]["content"])
            return {int(v["id"]): v for v in out.get("verdicts", []) if str(v.get("id", "")).isdigit()}
        except Exception:
            time.sleep(3)
    return {}


def _flag_keys(meta: dict) -> list[tuple]:
    return sorted((u["kind"], u["expected"], u["heard"]) for u in (meta.get("screen") or {}).get("unresolved", []))


class Renderer:
    def __init__(self, episode: Path):
        self.episode = episode
        self.script = read_record(episode / "script.json", "script")
        self.manifest_path = episode / "render.json"
        self.manifest = read_record(self.manifest_path, "render") if self.manifest_path.exists() else None
        self.asr_cache_path = episode / "chunks" / "asr-cache.json"
        self.asr_cache = json.loads(self.asr_cache_path.read_text()) if self.asr_cache_path.exists() else {}
        self.timers = {"synthesis_s": 0.0, "whisper_s": 0.0, "parakeet_s": 0.0, "judge_s": 0.0, "repair_synthesis_s": 0.0}
        self.discarded_takes = 0

    # ------------------------------------------------------------ recognition (cached by audio hash)
    def _asr(self, engine: str, wav: Path, audio_sha: str) -> dict:
        key = f"{engine}:{audio_sha}"
        if key in self.asr_cache:
            return self.asr_cache[key]
        t = time.time()
        r = _post_json((BREEZE if engine == "whisper" else PARAKEET) + "/transcribe", {"wav_path": str(wav)})
        self.timers[f"{engine}_s"] += time.time() - t
        if r["audio_sha256"] != audio_sha:
            raise GateError(f"{wav}: recogniser read different audio than recorded")
        self.asr_cache[key] = r
        self.asr_cache_path.write_text(json.dumps(self.asr_cache))
        return r

    # ------------------------------------------------------------ one take
    def _screen(self, chunk: dict, wav: Path, meta: dict) -> dict:
        text = chunk["text"]
        w = self._asr("whisper", wav, meta["audio_sha256"])
        # Timestamps beyond the real recording are recogniser artefacts (spec section 8).
        artefacts = [s for s in w.get("segments", []) if s["start"] > meta["duration_s"] + 0.25]
        w_flags = diff_flags(text, w["text"])
        result = {"whisper_text": w["text"], "whisper_flags": w_flags, "artefact_segments": artefacts,
                  "parakeet_text": None, "resolved": [], "unresolved": []}
        if not w_flags:
            return result
        k = self._asr("parakeet", wav, meta["audio_sha256"])
        result["parakeet_text"] = k["text"]
        k_flags = diff_flags(text, k["text"])
        shared = []
        for f in w_flags:
            partner = [g for g in k_flags if spans_overlap(f["exp_span"], g["exp_span"])]
            if not partner:
                result["resolved"].append({**f, "resolution": "whisper-only: Parakeet heard the expected words",
                                           "evidence": {"parakeet": k["text"]}})
            else:
                shared.append({**f, "parakeet_heard": " ".join(g["heard"] for g in partner),
                               "parakeet_words": [x for x in k.get("words", [])]})
        if shared:
            words = text.split()
            items = [{"expected": s["expected"] or "(nothing)", "whisper": s["heard"] or "(nothing)",
                      "parakeet": s["parakeet_heard"] or "(nothing)",
                      "context": " ".join(words[max(0, s["exp_span"][0] - 6):s["exp_span"][1] + 6])} for s in shared]
            t = time.time()
            verdicts = judge(items)
            self.timers["judge_s"] += time.time() - t
            for i, s in enumerate(shared):
                v = verdicts.get(i, {"verdict": "fault", "explanation": "judge returned no verdict"})
                entry = {k2: s[k2] for k2 in ("kind", "exp_span", "expected", "heard", "parakeet_heard")}
                entry.update(judge_verdict=v["verdict"], explanation=v.get("explanation", ""), judge=VLLM_MODEL)
                (result["resolved"] if v["verdict"] == "acceptable" else result["unresolved"]).append(entry)
        return result

    def _take(self, chunk: dict, attempt: int, identity: dict) -> dict:
        seed = BASE_SEED + attempt * RETAKE_SEED_STEP
        key = sha256_text(json.dumps([chunk["text_sha256"], identity, seed, self.script["chunking_version"]], sort_keys=True))
        cdir = self.episode / "chunks" / chunk["chunk_id"]
        wav = cdir / f"take{attempt}-seed{seed}.wav"
        meta_path = cdir / f"take{attempt}-seed{seed}.json"
        if meta_path.exists() and wav.exists():
            meta = json.loads(meta_path.read_text())
            if meta.get("cache_key") == key and sha256_file(wav) == meta["synth"]["audio_sha256"]:
                return meta  # verified cache hit
        t = time.time()
        s = _post_json(BREEZE + "/synthesize", {"text": chunk["text"], "seed": seed, "out_path": str(wav)})
        self.timers["synthesis_s" if attempt == 0 else "repair_synthesis_s"] += time.time() - t
        if sha256_file(wav) != s["audio_sha256"]:
            raise GateError(f"{wav}: written audio does not match service hash")
        meta = {"chunk_id": chunk["chunk_id"], "attempt": attempt, "seed": seed, "cache_key": key,
                "text_sha256": chunk["text_sha256"], "synth": s, "wav": str(wav.relative_to(self.episode)),
                "technical_problems": technical_problems(s, chunk["text"]),
                "retake_reason": None}
        meta["screen"] = None if meta["technical_problems"] else self._screen(chunk, wav, s)
        meta_path.write_text(json.dumps(meta, indent=1))
        return meta

    # ------------------------------------------------------------ whole episode
    def run(self, progress=print) -> dict:
        with episode_lock(self.episode):
            identity = synth_identity()
            identity_sha = sha256_text(json.dumps(identity, sort_keys=True))
            chunks = self.script["chunks"]
            prev = {c["chunk_id"]: c for c in (self.manifest or {}).get("chunks", [])}
            records, started = [], time.time()
            for n, chunk in enumerate(chunks, 1):
                old = prev.get(chunk["chunk_id"])
                if (old and old.get("status", "").startswith("accepted") and old["text_sha256"] == chunk["text_sha256"]
                        and old.get("identity_sha256") == identity_sha
                        and sha256_file(self.episode / old["wav"]) == old["audio_sha256"]):
                    records.append(old)
                    continue
                takes, reasons = [], []
                for attempt in range(0, MAX_RETAKES + 1):
                    meta = self._take(chunk, attempt, identity)
                    if attempt:
                        meta["retake_reason"] = reasons[-1]
                    takes.append(meta)
                    problem = meta["technical_problems"] or [f"{u['kind']}: expected '{u['expected']}' heard '{u['heard']}'"
                                                              for u in (meta["screen"] or {}).get("unresolved", [])]
                    if not problem:
                        break
                    # A narration glitch varies from seed to seed; a recogniser that can't spell a name or term
                    # ("Quantinuum" -> "continuum", "METR" -> "meta") mishears it identically every time. If a
                    # take's flags exactly repeat the previous seed's, stop retaking and resolve them as a
                    # recogniser artefact (2026-09-30: 3 wasted retakes each on five such chunks).
                    if (attempt and not meta["technical_problems"] and takes[-2]["screen"]
                            and _flag_keys(meta) == _flag_keys(takes[-2])):
                        for u in meta["screen"]["unresolved"]:
                            u["resolution"] = (f"recogniser artefact: identical mishearing on seeds "
                                               f"{takes[-2]['seed']} and {meta['seed']} (narration errors vary by seed)")
                        meta["screen"]["resolved"] += meta["screen"]["unresolved"]
                        meta["screen"]["unresolved"] = []
                        break
                    reasons.append("; ".join(problem))
                best = min(takes, key=lambda m: (len(m["technical_problems"]) * 100
                                                 + len((m["screen"] or {}).get("unresolved", [])), m["attempt"]))
                self.discarded_takes += len(takes) - 1
                unresolved = best["technical_problems"] + [u for u in (best["screen"] or {}).get("unresolved", [])]
                rec = {"chunk_id": chunk["chunk_id"], "block_id": chunk["block_id"], "text_sha256": chunk["text_sha256"],
                       "pause_after_ms": chunk["pause_after_ms"], "identity_sha256": identity_sha,
                       "status": "accepted" if not unresolved else "accepted_with_unresolved_flags",
                       "wav": best["wav"], "audio_sha256": best["synth"]["audio_sha256"],
                       "samples": best["synth"]["samples"], "duration_s": best["synth"]["duration_s"],
                       "seed": best["seed"], "attempt": best["attempt"], "takes": len(takes),
                       "retake_reasons": reasons, "resolved_flags": (best["screen"] or {}).get("resolved", []),
                       "unresolved": unresolved}
                records.append(rec)
                self._write_manifest(records, identity, identity_sha, complete=False)
                progress(f"{n}/{len(chunks)} {chunk['chunk_id']} {rec['status']} takes={len(takes)} "
                         f"{rec['duration_s']:.1f}s")
            manifest = self._write_manifest(records, identity, identity_sha, complete=True)
            manifest["wall_s"] = round(time.time() - started, 1)
            return manifest

    def _write_manifest(self, records, identity, identity_sha, complete: bool) -> dict:
        payload = {"source_sha256": self.script["source_sha256"], "episode_fingerprint": self.script["episode_fingerprint"],
                   "synthesis_identity": identity, "identity_sha256": identity_sha, "complete": complete,
                   "expected_chunks": len(self.script["chunks"]), "chunks": records,
                   "timers": {k: round(v, 1) for k, v in self.timers.items()},
                   "discarded_takes": self.discarded_takes,
                   "base_seed": BASE_SEED, "retake_seed_step": RETAKE_SEED_STEP, "max_retakes": MAX_RETAKES}
        write_record(self.manifest_path, "render", payload)
        return payload
