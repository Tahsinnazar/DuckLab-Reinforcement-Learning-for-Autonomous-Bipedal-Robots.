#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=${1:-Balance}
checkpoint=$(find "logs/rsl_rl/microduck_v2_${stage,,}" -name 'model_*.pt' -printf '%T@ %p\n' | sort -nr | sed -n '1s/^[^ ]* //p')
[[ -n "$checkpoint" ]] || { echo 'No checkpoint'; exit 1; }
uv run play "Mjlab-V2-${stage}-MicroDuck" --agent trained --checkpoint-file "$checkpoint" --num-envs "${2:-4}" --device cuda:0 --viewer native
