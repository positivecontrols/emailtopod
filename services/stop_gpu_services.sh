#!/bin/bash
docker stop -t 20 emailtopod-breeze emailtopod-parakeet >/dev/null 2>&1 || true
docker rm emailtopod-breeze emailtopod-parakeet >/dev/null 2>&1 || true
# Bring back whatever start_gpu_services.sh paused (EMAILTOPOD_PAUSE_UNITS).
for u in ${EMAILTOPOD_PAUSE_UNITS:-}; do
  systemctl is-enabled --quiet "$u" 2>/dev/null && sudo systemctl start --no-block "$u" || true
done
