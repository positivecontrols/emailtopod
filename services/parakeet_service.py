"""NVIDIA Parakeet TDT 0.6B v3 (NeMo, original .nemo, fp32) second-opinion recogniser.

Runs inside emailtopod-nemo:1, loaded once per episode alongside Breeze+Whisper.
  GET  /health
  POST /transcribe  {wav_path, start_s?, end_s?} -> text + word timestamps (optionally for an excerpt)
Never given the expected text.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
import threading
import time
from pathlib import Path

import librosa
import soundfile as sf
import torch
from fastapi import FastAPI
from pydantic import BaseModel

logging.disable(logging.WARNING)
import nemo  # noqa: E402
import nemo.collections.asr as nemo_asr  # noqa: E402

MODEL = Path("/models/parakeet-tdt-0.6b-v3/parakeet-tdt-0.6b-v3.nemo")
lock = threading.Lock()
app = FastAPI()
state: dict = {}


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


GPU_CAP_GB = float(os.environ.get("EMAILTOPOD_GPU_CAP_GB", "7"))


@app.on_event("startup")
def startup() -> None:
    # Hard cap on this process's PyTorch allocations (measured peak 5.06 GB): a runaway OOMs here,
    # not in the unified memory the LLM server needs.
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_CAP_GB * 1e9 / total))
    t = time.time()
    state["model"] = nemo_asr.models.ASRModel.restore_from(str(MODEL), map_location="cuda").eval()
    state["model_sha256"] = _sha(MODEL)
    state["load_s"] = round(time.time() - t, 1)


@app.get("/health")
def health() -> dict:
    return {"ok": True, "model": "nvidia/parakeet-tdt-0.6b-v3@541d1f99c6b0c3cd0b11a95167540bb8edefd82b (.nemo)",
            "model_sha256": state["model_sha256"], "dtype": str(next(state["model"].parameters()).dtype),
            "versions": {"nemo": nemo.__version__, "torch": torch.__version__}, "load_s": state["load_s"], "gpu_cap_gb": GPU_CAP_GB,
            "gpu_max_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}


class AsrReq(BaseModel):
    wav_path: str
    start_s: float | None = None
    end_s: float | None = None


@app.post("/transcribe")
def transcribe(r: AsrReq) -> dict:
    with lock:
        a, sr = sf.read(r.wav_path, dtype="float32")
        s = int((r.start_s or 0) * sr)
        e = int(r.end_s * sr) if r.end_s is not None else a.size
        a16 = librosa.resample(a[s:e], orig_sr=sr, target_sr=16000)
        with tempfile.NamedTemporaryFile(suffix=".wav") as tmp:
            sf.write(tmp.name, a16, 16000)
            t = time.time()
            out = state["model"].transcribe([tmp.name], timestamps=True, verbose=False)[0]
        words = [{"word": w["word"], "start": round(w["start"] + (r.start_s or 0), 3),
                  "end": round(w["end"] + (r.start_s or 0), 3)} for w in out.timestamp.get("word", [])]
        return {"text": out.text, "words": words, "asr_s": round(time.time() - t, 2),
                "excerpt": [r.start_s, r.end_s], "audio_sha256": _sha(Path(r.wav_path)),
                "model": "parakeet-tdt-0.6b-v3 (NeMo, fp32)"}
