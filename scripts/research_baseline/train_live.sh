#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYGLFW_LIBRARY_VARIANT="${PYGLFW_LIBRARY_VARIANT:-x11}"
if [[ -z "${PYGLFW_LIBRARY:-}" ]]; then
  for lib in .venv/lib/python*/site-packages/glfw/x11/libglfw.so; do
    if [[ -f "$lib" ]]; then
      export PYGLFW_LIBRARY="$PWD/$lib"
      break
    fi
  done
fi
exec uv run python -m mjlab_microduck.research_baseline train-live "$@"
