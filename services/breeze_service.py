"""Breeze-TTS-2 synthesis + Whisper large-v3-turbo recognition, loaded once per episode.

Runs inside emailtopod-breeze:1. One request at a time (lock); the orchestrator on the host drives it.
  GET  /health       model identities, runtime versions, effective synthesis config
  POST /synthesize   {text, seed, out_path} -> 24 kHz mono float WAV written atomically + metadata
  POST /transcribe   {wav_path} -> Whisper long-form transcript with segment timestamps
Whisper is never given the expected text as a prompt (spec section 7).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import librosa
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

sys.path.insert(0, "/opt/breeze")
from breeze_infer.runtime import load_runtime, resolve_device, set_all_seeds, update_generation_config_for_breeze  # noqa: E402
from breeze_infer.templates import get_template, prepare_inputs, select_template_name  # noqa: E402
from models.fast_streaming import FastBreezeStreamingRuntime, FastStreamingConfig  # noqa: E402
from models.warmup_profile import load_warmup_profile  # noqa: E402
from transformers import WhisperForConditionalGeneration, WhisperProcessor  # noqa: E402
import transformers  # noqa: E402

BREEZE_DIR = Path("/models/Breeze-TTS-2")
WHISPER_DIR = Path("/models/whisper-large-v3-turbo")
VOICE_DIR = Path(os.environ.get("VOICE_DIR", "/voice"))
PROFILE = Path(os.environ.get("FAST_PROFILE", "/opt/breeze/configs/fast.json"))  # upstream buckets (prefill <= 512)
PREFILL_MODE = os.environ.get("BREEZE_PREFILL_MODE", "graph")  # "graph" = --fast-all; "eager" = all fast except prefill
GPU_CAP_GB = float(os.environ.get("EMAILTOPOD_GPU_CAP_GB", "20"))

# Spec section 6 settings + the --fast-all decision (A/B listening test). max_seq_len stays at the measured 2048: raising it
# (with extra prefill graphs) caused the 2026-09-29 watchdog restart. The sequence limit covers reference +
# text + generated frames, so the effective generation cap is max_seq_len - prefill (~1300-1600 frames,
# ~100-130 s of audio), not the spec's 4096; a normal 600-char chunk needs ~500.
SYNTH = {
    "speaker": "S0", "temperature": 0.9, "top_k": 50, "top_p": 1.0, "guidance_scale": 4.0,
    "max_new_tokens": 2048, "max_seq_len": 2048, "repetition_penalty": 1.1,
    "fast_all": True if PREFILL_MODE == "graph" else None, "prefill_mode": PREFILL_MODE,
    "attn_implementation": "eager", "sample_rate": 24000, "gpu_cap_gb": GPU_CAP_GB,
}

lock = threading.Lock()
app = FastAPI()
state: dict = {}


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _load() -> None:
    # Hard cap on this process's PyTorch allocations (incl. CUDA-graph pools): a runaway fails here with an
    # OOM instead of starving the unified memory the LLM server lives in.
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_CAP_GB * 1e9 / total))
    t0 = time.time()
    voice = json.loads((VOICE_DIR / "voice.json").read_text())
    for key, name in (("reference_wav_sha256", "reference.wav"), ("reference_text_sha256", "reference.txt"),
                      ("instruction_sha256", "instruction.txt")):
        if _sha(VOICE_DIR / name) != voice[key]:
            raise RuntimeError(f"voice pack {name} does not match voice.json hash")
    tok, model, at = load_runtime(BREEZE_DIR, device=resolve_device(), attn_implementation=SYNTH["attn_implementation"])
    update_generation_config_for_breeze(model)
    rt = FastBreezeStreamingRuntime(model, at, FastStreamingConfig(
        max_new_tokens=SYNTH["max_new_tokens"], max_seq_len=SYNTH["max_seq_len"], fast_all=SYNTH["fast_all"],
        fast_text_encoder=True, fast_backbone_prefill=(PREFILL_MODE == "graph"), fast_backbone_decode=True,
        fast_depth_decoder=True, fast_codec=True,
        repetition_penalty=SYNTH["repetition_penalty"]), tokenizer=tok)
    t_load = time.time() - t0
    # A voice may pin its own warmup profile (a pure clone runs at CFG 1, i.e. batch-1 graphs only; upstream's
    # profile has batch-1 prefill graphs only up to 256 tokens). Pinned by hash in voice.json -> in the fingerprint.
    profile = PROFILE
    if voice.get("fast_profile") and "FAST_PROFILE" not in os.environ:
        profile = Path("/pipeline") / voice["fast_profile"]
        if _sha(profile) != voice["fast_profile_sha256"]:
            raise RuntimeError("voice fast_profile does not match voice.json hash")
    state["profile"] = profile
    prof = replace(load_warmup_profile(profile), codec_chunk_frames=rt.codec_chunk_frames)
    warm = rt.warmup_from_profile(prof)
    t_warm = time.time() - t0 - t_load
    wp = WhisperProcessor.from_pretrained(WHISPER_DIR)
    wm = WhisperForConditionalGeneration.from_pretrained(WHISPER_DIR, torch_dtype=torch.float16).cuda().eval()
    state.update(tok=tok, model=model, at=at, rt=rt, wp=wp, wm=wm, voice=voice,
                 ref_text=(VOICE_DIR / "reference.txt").read_text(encoding="utf-8").strip(),
                 instruction=(VOICE_DIR / "instruction.txt").read_text(encoding="utf-8").strip(),
                 timings={"breeze_load_s": round(t_load, 1), "fast_warmup_s": round(t_warm, 1),
                          "whisper_load_s": round(time.time() - t0 - t_load - t_warm, 1)},
                 warmup_manifest_ms=warm.get("total_elapsed_ms"))


@app.on_event("startup")
def startup() -> None:
    _load()


@app.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "breeze_model": "BreezeBlue/Breeze-TTS-2@3e28c5151381a722f1d8661b4118c298caa77aa4",
        "breeze_code": (Path("/opt/breeze/UPSTREAM_COMMIT").read_text().strip()),
        "whisper_model": "openai/whisper-large-v3-turbo@41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
        "whisper_dtype": "float16",
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "cuda": torch.version.cuda},
        "synthesis": SYNTH,
        "fast_profile": str(state.get("profile", PROFILE)),
        "fast_profile_sha256": _sha(state.get("profile", PROFILE)),
        "voice": {**{k: state["voice"][k] for k in ("voice_id", "reference_wav_sha256", "reference_text_sha256",
                                                    "instruction_sha256")},
                  "cfg_scale": float(state["voice"].get("cfg_scale", SYNTH["guidance_scale"]))},
        "timings": state["timings"],
        "gpu_max_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
    }


class SynthReq(BaseModel):
    text: str
    seed: int = 42
    out_path: str


@app.post("/synthesize")
def synthesize(r: SynthReq) -> dict:
    with lock:
        rt, tok, model, at = state["rt"], state["tok"], state["model"], state["at"]
        req = {"id": "chunk", "text": r.text, "speaker": SYNTH["speaker"],
               "ref_audio_path": str(VOICE_DIR / "reference.wav"), "ref_text": state["ref_text"],
               "instruction": state["instruction"]}
        set_all_seeds(r.seed)
        # A pure clone (no instruction) has no negative prompt: upstream runs Voice Clone without CFG. The CFG 4 of
        # the spec strengthens instruction-following (design/direction voices). Per voice, from voice.json.
        cfg = float(state["voice"].get("cfg_scale", SYNTH["guidance_scale"]))
        inputs = prepare_inputs(tok, at, model, [req], get_template(select_template_name(req)),
                                guidance_scale=cfg, guidance_scale_ref=None, guidance_scale_ins=None)
        prefill_len = int(inputs["input_ids"].shape[-1]) if "input_ids" in inputs else None
        frames = {"n": 0}
        t = time.time()
        audio = [c.audio for c in rt.iter_audio_chunks(inputs, request_id="chunk", seed=r.seed,
                                                       token_observer=lambda f: frames.__setitem__("n", frames["n"] + 1))]
        wall = time.time() - t
        a = np.concatenate(audio).astype(np.float32) if audio else np.zeros(0, np.float32)
        budget = SYNTH["max_seq_len"] - 1 - (prefill_len or 0)
        hit_cap = frames["n"] >= min(SYNTH["max_new_tokens"] - 1, budget - 1)
        out = Path(r.out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".part.wav")
        sf.write(tmp, a, rt.sample_rate, subtype="FLOAT")
        os.replace(tmp, out)
        return {"samples": int(a.size), "sample_rate": rt.sample_rate, "duration_s": a.size / rt.sample_rate,
                "codec_frames": frames["n"], "hit_generation_cap": hit_cap, "prefill_len": prefill_len,
                "generation_budget_frames": budget,
                "synthesis_s": round(wall, 2), "finite": bool(np.isfinite(a).all()),
                "peak": float(np.abs(a).max()) if a.size else 0.0,
                "rms": float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0,
                "audio_sha256": _sha(out)}


class AsrReq(BaseModel):
    wav_path: str


@app.post("/transcribe")
def transcribe(r: AsrReq) -> dict:
    with lock:
        a, sr = sf.read(r.wav_path, dtype="float32")
        dur = a.size / sr
        a16 = librosa.resample(a, orig_sr=sr, target_sr=16000)
        proc, m = state["wp"], state["wm"]
        # Long-form (no 30 s truncation); no prompt with the expected text.
        feats = proc(a16, sampling_rate=16000, return_tensors="pt", truncation=False, padding="longest",
                     return_attention_mask=True)
        if feats.input_features.shape[-1] < 3000:
            feats = proc(a16, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
        t = time.time()
        out = m.generate(feats.input_features.cuda().half(), attention_mask=feats.attention_mask.cuda(),
                         language="en", task="transcribe", return_timestamps=True,
                         condition_on_prev_tokens=False, return_segments=True)
        seqs = out["sequences"] if isinstance(out, dict) else out
        text = proc.batch_decode(seqs, skip_special_tokens=True)[0].strip()
        segments = []
        if isinstance(out, dict) and out.get("segments"):
            for s in out["segments"][0]:
                segments.append({"start": float(s["start"]), "end": float(s["end"]),
                                 "text": proc.decode(s["tokens"], skip_special_tokens=True).strip()})
        return {"text": text, "segments": segments, "audio_duration_s": dur, "asr_s": round(time.time() - t, 2),
                "model": "whisper-large-v3-turbo fp16", "audio_sha256": _sha(Path(r.wav_path))}
