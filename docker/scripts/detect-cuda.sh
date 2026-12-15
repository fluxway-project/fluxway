#!/usr/bin/env bash
set -euo pipefail

MODE="major"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            if [[ $# -lt 2 ]]; then
                echo "ERROR: --mode requires a value." >&2
                exit 1
            fi
            MODE="$2"
            shift 2
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc is not available; cannot detect CUDA version." >&2
    exit 1
fi

CUDA_MAJOR="$(nvcc --version | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p' | head -n 1)"
if [[ -z "${CUDA_MAJOR}" ]]; then
    echo "ERROR: Failed to parse CUDA major version from 'nvcc --version'." >&2
    exit 1
fi

case "${CUDA_MAJOR}" in
    12|13)
        ;;
    *)
        echo "ERROR: Unsupported CUDA major version '${CUDA_MAJOR}' (supported: 12, 13)." >&2
        exit 1
        ;;
esac

case "${MODE}" in
    major)
        echo "${CUDA_MAJOR}"
        ;;
    fluxway-extra)
        echo "cuda${CUDA_MAJOR}x"
        ;;
    rapids-suffix)
        echo "cu${CUDA_MAJOR}"
        ;;
    *)
        echo "ERROR: Unknown mode '${MODE}' (expected: major, fluxway-extra, rapids-suffix)." >&2
        exit 1
        ;;
esac
