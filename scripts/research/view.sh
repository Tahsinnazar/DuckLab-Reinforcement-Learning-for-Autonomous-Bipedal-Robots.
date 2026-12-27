#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:-custom}; count=${2:-4}; viewer=${3:-native}
case "$mode" in baseline) task=Mjlab-StandUp-Flat-MicroDuck; folder=microduck_stand;; custom) task=Mjlab-FiveStar-Flat-MicroDuck; folder=microduck_five_star;; *) exit 2;; esac
checkpoint=${4:-$(find "logs/rsl_rl/$folder" -name 'model_*.pt' -printf '%T@ %p\n' | sort -nr | sed -n '1s/^[^ ]* //p')}
[[ -f "$checkpoint" ]] || { echo 'No checkpoint found'; exit 1; }
uv run play "$task" --agent trained --checkpoint-file "$checkpoint" --num-envs "$count" --device cuda:0 --viewer "$viewer"
