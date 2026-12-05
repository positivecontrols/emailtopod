#!/bin/bash
# Start the per-episode GPU services (Breeze+Whisper :7861, Parakeet :7862) and wait for health.
#
# Safeguards (after the 2026-09-29 incident where an unmeasured config change starved the LLM server that
# shares this machine's unified memory, and its watchdog restarted it):
#   1. Configuration fingerprint gate: a production start is refused unless this exact configuration
#      (service code, images, voice, prefill mode, GPU caps) has a measured load-test record under
#      services/measured/. EMAILTOPOD_START_MODE=measure is used only by the load test itself.
#   2. Drop reclaimable page cache first (on GB10 unified memory, CUDA allocations don't reclaim cache
#      fast enough), then gate on MemFree, not MemAvailable. Waits instead of forcing.
#   3. Hard per-process PyTorch caps inside each service (EMAILTOPOD_GPU_CAP_GB).
set -euo pipefail
P=$(cd "$(dirname "$0")/.." && pwd)
EPISODES=${EMAILTOPOD_EPISODES:-$HOME/emailtopod-episodes}
VOICE=${EMAILTOPOD_VOICE:-$P/voice/british-male-a-trim17}
PREFILL_MODE=${BREEZE_PREFILL_MODE:-graph}
BREEZE_CAP=${EMAILTOPOD_BREEZE_CAP_GB:-20}
PARAKEET_CAP=${EMAILTOPOD_PARAKEET_CAP_GB:-7}
MODE=${EMAILTOPOD_START_MODE:-production}
MIN_FREE_MB=${EMAILTOPOD_MIN_FREE_MB:-40000}
WAIT_MAX_S=${EMAILTOPOD_MEM_WAIT_S:-3600}

fingerprint() {
  { sha256sum $P/services/breeze_service.py $P/services/parakeet_service.py $VOICE/voice.json | awk '{print $1}'
    docker image inspect -f '{{.Id}}' emailtopod-breeze:1 emailtopod-nemo:1
    echo "prefill=$PREFILL_MODE breeze_cap=$BREEZE_CAP parakeet_cap=$PARAKEET_CAP"; } | sha256sum | cut -c1-16
}
FP=$(fingerprint)
echo "config fingerprint $FP" >&2
if [ "$MODE" = production ] && [ ! -f "$P/services/measured/$FP.json" ]; then
  echo "CONFIG_NOT_MEASURED $FP: run the load test for this configuration first" >&2; exit 78
fi

# Other GPU services that should step aside for the render (space-separated systemd units, e.g. another
# resident TTS). stop_gpu_services.sh starts them again.
for u in ${EMAILTOPOD_PAUSE_UNITS:-}; do
  if systemctl is-active --quiet "$u" 2>/dev/null; then
    echo "pausing $u for the render" >&2; sudo systemctl stop "$u"
  fi
done

waited=0
while :; do
  sync; echo 1 | sudo tee /proc/sys/vm/drop_caches >/dev/null
  free_mb=$(awk '/^MemFree:/{print int($2/1024)}' /proc/meminfo)
  [ "$free_mb" -ge "$MIN_FREE_MB" ] && break
  if [ "$waited" -ge "$WAIT_MAX_S" ]; then
    echo "MEMORY_GATE_TIMEOUT free=${free_mb}MB need=${MIN_FREE_MB}MB" >&2; exit 75
  fi
  echo "memory gate: free=${free_mb}MB < ${MIN_FREE_MB}MB, waiting" >&2
  sleep 60; waited=$((waited+60))
done
echo "memory gate passed: free=${free_mb}MB" >&2

docker rm -f emailtopod-breeze emailtopod-parakeet >/dev/null 2>&1 || true
docker run -d --name emailtopod-breeze --user $(id -u):$(id -g) -e HOME=/tmp -e USER="$(id -un)" -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor --gpus all --ipc=host -p 127.0.0.1:7861:7861 \
  -v $P/models:/models:ro -v $P/vendor/breeze-tts:/opt/breeze:ro -v $P:/pipeline:ro -v $VOICE:/voice:ro \
  -v $EPISODES:$EPISODES -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e BREEZE_PREFILL_MODE=$PREFILL_MODE -e EMAILTOPOD_GPU_CAP_GB=$BREEZE_CAP -w /opt/breeze \
  --entrypoint python emailtopod-breeze:1 -m uvicorn --app-dir /pipeline/services breeze_service:app \
  --host 0.0.0.0 --port 7861 --log-level warning >/dev/null
docker run -d --name emailtopod-parakeet --user $(id -u):$(id -g) -e HOME=/tmp -e USER="$(id -un)" -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor --gpus all --ipc=host -p 127.0.0.1:7862:7862 \
  -v $P/models:/models:ro -v $P:/pipeline:ro -v $EPISODES:$EPISODES -e HF_HUB_OFFLINE=1 \
  -e EMAILTOPOD_GPU_CAP_GB=$PARAKEET_CAP \
  --entrypoint python emailtopod-nemo:1 -m uvicorn --app-dir /pipeline/services parakeet_service:app \
  --host 0.0.0.0 --port 7862 --log-level warning >/dev/null

for port in 7861 7862; do
  for i in $(seq 1 90); do
    curl -sf -m 5 http://127.0.0.1:$port/health >/dev/null && break
    for c in emailtopod-breeze emailtopod-parakeet; do
      if [ "$(docker inspect -f '{{.State.Running}}' $c 2>/dev/null)" != "true" ]; then
        echo "SERVICE_DIED $c" >&2; docker logs --tail 30 $c >&2 || true
        $P/services/stop_gpu_services.sh; exit 1
      fi
    done
    sleep 5
  done
  curl -sf -m 5 http://127.0.0.1:$port/health >/dev/null || { echo "SERVICE_TIMEOUT :$port" >&2; $P/services/stop_gpu_services.sh; exit 1; }
done
echo "$FP"
