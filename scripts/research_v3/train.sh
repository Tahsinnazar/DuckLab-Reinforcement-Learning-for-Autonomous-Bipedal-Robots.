#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
stage=${1:-Motion}; shift || true
uv run train "Mjlab-V3-${stage}-MicroDuck" --env.scene.num-envs 64 --agent.max_iterations 500 "$@"
