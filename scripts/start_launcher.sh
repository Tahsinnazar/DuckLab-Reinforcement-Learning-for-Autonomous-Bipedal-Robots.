#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! curl -sf http://127.0.0.1:8080/api/health >/dev/null; then
  ./scripts/start_ducklab.sh &
  for _ in $(seq 1 40); do
    if curl -sf http://127.0.0.1:8080/api/health >/dev/null; then
      break
    fi
    sleep 0.5
  done
fi
echo "Training launcher: http://127.0.0.1:8080"
if command -v xdg-open >/dev/null; then
  xdg-open "http://127.0.0.1:8080" >/dev/null 2>&1 || true
fi
