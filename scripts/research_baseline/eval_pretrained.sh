#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
ONNX="${1:-pretrained/velstand.onnx}"
shift || true
exec uv run python -m mjlab_microduck.research_baseline eval-pretrained --onnx "$ONNX" --task velstand "$@"
