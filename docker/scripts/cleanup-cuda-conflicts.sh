#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUDA_MAJOR="$("${SCRIPT_DIR}/detect-cuda.sh" --mode major)"

if [[ "${CUDA_MAJOR}" == "13" ]] && python3 -m pip show cupy-cuda12x >/dev/null 2>&1; then
    python3 -m pip uninstall -y cupy-cuda12x
fi
