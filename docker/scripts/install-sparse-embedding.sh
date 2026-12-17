#!/usr/bin/env bash
set -euo pipefail

REPO="fluxway-project/sparse_embedding"
TAG="nightly"
WHEEL_URL=""
EXTRAS="pylance"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --repo)
            REPO="$2"
            shift 2
            ;;
        --tag)
            TAG="$2"
            shift 2
            ;;
        --wheel-url)
            WHEEL_URL="$2"
            shift 2
            ;;
        --extras)
            EXTRAS="$2"
            shift 2
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

WORK_DIR="$(mktemp -d /tmp/sparse-embedding-wheel.XXXXXX)"
trap 'rm -rf "${WORK_DIR}"' EXIT

if [[ -n "${WHEEL_URL}" ]]; then
    source_args=("sparse_embedding @ ${WHEEL_URL}")
else
    source_args=(--find-links "https://github.com/${REPO}/releases/expanded_assets/${TAG}" sparse_embedding)
fi

python3 -m pip download --no-index --no-deps --only-binary=:all: \
    --dest "${WORK_DIR}" "${source_args[@]}"

shopt -s nullglob
wheels=("${WORK_DIR}"/sparse_embedding-*.whl)
if (( ${#wheels[@]} != 1 )); then
    echo "Expected exactly one sparse_embedding wheel." >&2
    exit 1
fi

SPEC="${wheels[0]}"
if [[ -n "${EXTRAS}" ]]; then
    SPEC+="[${EXTRAS}]"
fi

python3 -m pip install --upgrade "${SPEC}"
python3 -I -c "import sparse_embedding"
