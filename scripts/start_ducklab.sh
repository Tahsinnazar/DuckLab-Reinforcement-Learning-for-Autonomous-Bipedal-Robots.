#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${DUCKLAB_PORT:-8080}"
HOST="${DUCKLAB_HOST:-127.0.0.1}"

uv sync --extra ducklab >/dev/null

if [[ ! -d ducklab/web/node_modules ]]; then
  (cd ducklab/web && npm install)
fi
(cd ducklab/web && npm run build)

echo "DuckLab serving on http://${HOST}:${PORT}"
exec uv run --extra ducklab python -m mjlab_microduck.ducklab --host "$HOST" --port "$PORT"
