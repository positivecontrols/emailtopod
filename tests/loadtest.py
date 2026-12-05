"""Measured load test for one GPU-service configuration (safeguard 4: re-measure on any config change).

Starts the real services in measure mode, synthesizes the longest realistic chunk and an A/B paragraph,
checks both with Whisper and Parakeet, samples memory every 0.5 s, and writes
services/measured/<fingerprint>.json only if every pass criterion holds. For the duration of the test it
also stops the pipeline containers itself if MemAvailable falls below ABORT_MB (test instrumentation).

usage: loadtest.py <voice_dir> <prefill_mode graph|eager> <label>
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from emailtopod.script import chunk_block  # noqa: E402

P = Path(__file__).resolve().parent.parent
ABORT_MB, PASS_MIN_AVAIL_MB, PASS_MAX_PSI = 10_000, 10_000, 5.0
AB_TEXT = Path(os.environ.get("EMAILTOPOD_AB_TEXT", P / "work/audition/text.txt")).read_text().strip()


def meminfo() -> tuple[int, int, float]:
    m = {l.split(":")[0]: int(l.split()[1]) // 1024 for l in open("/proc/meminfo")}
    psi = float(open("/proc/pressure/memory").readline().split()[1].split("=")[1])
    return m["MemAvailable"], m["MemFree"], psi


def post(port: int, path: str, body: dict, timeout: int = 900) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(port: int, path: str) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=30) as r:
        return json.loads(r.read())


def main() -> int:
    voice, mode, label = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3]
    out = Path(os.path.expanduser("~/emailtopod-episodes")) / "_loadtest" / label  # mounted in both containers
    out.mkdir(parents=True, exist_ok=True)
    # Longest realistic chunk from the sample email's longest paragraph.
    blocks = json.loads(next(Path(os.path.expanduser("~/emailtopod-episodes")).glob("2026-09-29_daily-update_*/blocks.json")).read_text())["blocks"]
    longest = max((b["text"] for b in blocks if b["kind"] == "text"), key=len)
    long_chunk = max(chunk_block(longest), key=len)

    samples, stop, aborted = [], threading.Event(), {"v": False}

    def sampler():
        while not stop.is_set():
            a, f, p = meminfo()
            samples.append((time.time(), a, f, p))
            if a < ABORT_MB and not aborted["v"]:
                aborted["v"] = True
                subprocess.run([str(P / "services/stop_gpu_services.sh")])
            time.sleep(0.5)

    base = meminfo()
    t0 = time.time()
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    env = dict(os.environ, EMAILTOPOD_VOICE=str(voice), BREEZE_PREFILL_MODE=mode, EMAILTOPOD_START_MODE="measure")
    started = subprocess.run([str(P / "services/start_gpu_services.sh")], env=env, capture_output=True, text=True)
    result: dict = {"label": label, "voice": str(voice), "prefill_mode": mode, "baseline": base,
                    "start_stderr": started.stderr[-2000:], "passed": False}
    try:
        if started.returncode != 0:
            result["error"] = f"start failed rc={started.returncode}"
            return 1
        fp = started.stdout.strip().splitlines()[-1]
        result["fingerprint"] = fp
        result["startup_s"] = round(time.time() - t0, 1)
        result["health_breeze"], result["health_parakeet"] = get(7861, "/health"), get(7862, "/health")
        runs = {}
        for name, text in (("long_chunk", long_chunk), ("ab_paragraph", AB_TEXT)):
            wav = out / f"{name}.wav"
            s = post(7861, "/synthesize", {"text": text, "seed": 42, "out_path": str(wav)})
            w = post(7861, "/transcribe", {"wav_path": str(wav)})
            k = post(7862, "/transcribe", {"wav_path": str(wav)})
            runs[name] = {"text": text, "chars": len(text), "synth": s, "whisper": w["text"], "parakeet": k["text"],
                          "rtf": round(s["synthesis_s"] / max(s["duration_s"], 0.01), 2)}
        ref = out / "reference.wav"  # copy into the shared mount so both services can read it
        ref.write_bytes((voice / "reference.wav").read_bytes())
        runs["reference_check"] = {"expected": (voice / "reference.txt").read_text().strip(),
                                   "whisper": post(7861, "/transcribe", {"wav_path": str(ref)})["text"],
                                   "parakeet": post(7862, "/transcribe", {"wav_path": str(ref)})["text"]}
        result["runs"] = runs
        result["health_breeze_after"] = get(7861, "/health")
        result["health_parakeet_after"] = get(7862, "/health")
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
    finally:
        for c in ("emailtopod-breeze", "emailtopod-parakeet"):
            logs = subprocess.run(["docker", "logs", "--tail", "200", c], capture_output=True, text=True)
            (out / f"{c}.log").write_text(logs.stdout + logs.stderr)
        subprocess.run([str(P / "services/stop_gpu_services.sh")])
        time.sleep(3)
        stop.set()
        th.join()
        wd = subprocess.run(["journalctl", "-u", "vllm-watchdog", "--since", f"@{int(t0)}", "--no-pager", "-q"],
                            capture_output=True, text=True).stdout
        watchdog_events = [l for l in wd.splitlines() if "RESTARTING" in l or "pressure HIGH" in l or "available LOW" in l]
        result["memory"] = {"baseline_avail_mb": base[0], "baseline_free_mb": base[1],
                            "min_avail_mb": min(s[1] for s in samples), "min_free_mb": min(s[2] for s in samples),
                            "max_psi_avg10": max(s[3] for s in samples),
                            "peak_use_mb_vs_baseline_avail": base[0] - min(s[1] for s in samples)}
        result["watchdog_events"] = watchdog_events
        result["aborted_by_test"] = aborted["v"]
        m = result["memory"]
        result["passed"] = bool(result.get("runs") and not result.get("error") and not aborted["v"]
                                and not watchdog_events and m["min_avail_mb"] >= PASS_MIN_AVAIL_MB
                                and m["max_psi_avg10"] < PASS_MAX_PSI
                                and not any(r.get("synth", {}).get("hit_generation_cap") for r in result.get("runs", {}).values()))
        (out / "result.json").write_text(json.dumps(result, indent=2))
        if result["passed"]:
            (P / "services/measured").mkdir(exist_ok=True)
            (P / "services/measured" / f"{result['fingerprint']}.json").write_text(json.dumps(result, indent=2))
        print(json.dumps({"label": label, "passed": result["passed"], "error": result.get("error"),
                          "memory": result["memory"], "watchdog_events": watchdog_events}, indent=1))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
