#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:-custom}; envs=${2:-64}; iterations=${3:-5}
case "$mode" in baseline) task=Mjlab-StandUp-Flat-MicroDuck;; custom) task=Mjlab-FiveStar-Flat-MicroDuck;; *) echo 'Use baseline or custom'; exit 2;; esac
uv run train "$task" --env.scene.num-envs "$envs" --agent.max_iterations "$iterations"
