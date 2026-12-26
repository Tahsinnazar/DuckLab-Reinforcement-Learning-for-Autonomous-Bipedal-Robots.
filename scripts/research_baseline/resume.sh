#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
CKPT="${1:?checkpoint path required}"
shift
exec uv run python -m mjlab_microduck.research_baseline resume --resume "$CKPT" "$@"
