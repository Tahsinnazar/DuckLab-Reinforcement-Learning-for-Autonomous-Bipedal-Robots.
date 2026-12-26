#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec uv run python -m mjlab_microduck.research_baseline train-fast-reset "$@"
