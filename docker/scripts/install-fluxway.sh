#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SRC_DIR=""
EXTRAS=""
PIP_GROUPS=""
AUTO_CUDA="false"
UPGRADE="true"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --src)
            SRC_DIR="$2"
            shift 2
            ;;
        --extras)
            EXTRAS="$2"
            shift 2
            ;;
        --groups)
            PIP_GROUPS="$2"
            shift 2
            ;;
        --auto-cuda)
            AUTO_CUDA="$2"
            shift 2
            ;;
        --upgrade)
            UPGRADE="$2"
            shift 2
            ;;
        *)
            echo "ERROR: Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [[ -z "${SRC_DIR}" || ! -f "${SRC_DIR}/pyproject.toml" ]]; then
    echo "ERROR: --src must point to a Fluxway source directory containing pyproject.toml (got '${SRC_DIR}')." >&2
    exit 1
fi

if [[ "${AUTO_CUDA}" != "true" && "${AUTO_CUDA}" != "false" ]]; then
    echo "ERROR: --auto-cuda must be 'true' or 'false' (got '${AUTO_CUDA}')." >&2
    exit 1
fi

if [[ "${UPGRADE}" != "true" && "${UPGRADE}" != "false" ]]; then
    echo "ERROR: --upgrade must be 'true' or 'false' (got '${UPGRADE}')." >&2
    exit 1
fi

declare -a EXTRA_LIST=()
if [[ -n "${EXTRAS}" ]]; then
    IFS=',' read -r -a RAW_EXTRAS <<< "${EXTRAS}"
    for item in "${RAW_EXTRAS[@]}"; do
        trimmed="${item//[[:space:]]/}"
        if [[ -n "${trimmed}" ]]; then
            EXTRA_LIST+=("${trimmed}")
        fi
    done
fi

if [[ "${AUTO_CUDA}" == "true" ]]; then
    CUDA_EXTRA="$("${SCRIPT_DIR}/detect-cuda.sh" --mode fluxway-extra)"
    "${SCRIPT_DIR}/cleanup-cuda-conflicts.sh"

    already_present=0
    if [[ ${#EXTRA_LIST[@]} -gt 0 ]]; then
        for item in "${EXTRA_LIST[@]}"; do
            if [[ "${item}" == "${CUDA_EXTRA}" ]]; then
                already_present=1
                break
            fi
        done
    fi
    if [[ "${already_present}" -eq 0 ]]; then
        EXTRA_LIST+=("${CUDA_EXTRA}")
    fi
fi

if [[ -n "${PIP_GROUPS}" ]]; then
    declare -a GROUP_ARGS=()
    IFS=',' read -r -a RAW_GROUPS <<< "${PIP_GROUPS}"
    for grp in "${RAW_GROUPS[@]}"; do
        trimmed="${grp//[[:space:]]/}"
        if [[ -n "${trimmed}" ]]; then
            GROUP_ARGS+=(--group "${trimmed}")
        fi
    done
    if [[ ${#GROUP_ARGS[@]} -gt 0 ]]; then
        (cd "${SRC_DIR}" && python3 -m pip install "${GROUP_ARGS[@]}")
    fi
fi

WHEEL_DIR="$(mktemp -d /tmp/fluxway-wheel.XXXXXX)"
trap 'rm -rf "${WHEEL_DIR}"' EXIT

python3 -m pip wheel --no-deps --wheel-dir "${WHEEL_DIR}" "${SRC_DIR}"
WHEEL_PATH="$(find "${WHEEL_DIR}" -maxdepth 1 -type f -name 'fluxway-*.whl' -print -quit)"
if [[ -z "${WHEEL_PATH}" ]]; then
    echo "ERROR: Failed to locate built fluxway wheel in ${WHEEL_DIR}." >&2
    exit 1
fi

SPEC="${WHEEL_PATH}"
if [[ ${#EXTRA_LIST[@]} -gt 0 ]]; then
    JOINED_EXTRAS="$(IFS=','; echo "${EXTRA_LIST[*]}")"
    SPEC="${WHEEL_PATH}[${JOINED_EXTRAS}]"
fi

declare -a PIP_INSTALL_ARGS=()
if [[ "${UPGRADE}" == "true" ]]; then
    PIP_INSTALL_ARGS+=(--upgrade)
fi

python3 -m pip install "${PIP_INSTALL_ARGS[@]}" "${SPEC}"
python3 -I -c "import fluxway"
