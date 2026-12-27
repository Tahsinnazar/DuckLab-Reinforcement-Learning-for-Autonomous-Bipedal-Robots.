#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=${1:-Motion}
checkpoint=${3:-$(find "logs/rsl_rl/microduck_v3_${stage,,}" -name 'model_*.pt' -printf '%T@ %p\n' | sort -nr | sed -n '1s/^[^ ]* //p')}
[[ -f "$checkpoint" ]] || { echo 'Checkpoint missing'; exit 1; }
uv run play "Mjlab-V3-${stage}-MicroDuck" --agent trained --checkpoint-file "$checkpoint" --num-envs "${2:-4}" --device cuda:0 --viewer native
