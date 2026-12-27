#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=${1:-Balance}; shift || true
uv run train "Mjlab-V2-${stage}-MicroDuck" --env.scene.num-envs 128 --agent.max_iterations 1000 "$@"
