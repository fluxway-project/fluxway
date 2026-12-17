#!/usr/bin/env bash
set -euo pipefail

WORK_DIR="$(mktemp -d /tmp/perfetto-install.XXXXXX)"
trap 'rm -rf "${WORK_DIR}"' EXIT

PERFETTO_SCRIPT="${WORK_DIR}/trace_processor"
export XDG_DATA_HOME="${WORK_DIR}/share"

curl -fsSL https://get.perfetto.dev/trace_processor -o "${PERFETTO_SCRIPT}"
python3 "${PERFETTO_SCRIPT}" --version

SHELL_BIN="$(find "${XDG_DATA_HOME}/perfetto/prebuilts" -type f -name 'trace_processor_shell-*' -print -quit)"
if [[ -z "${SHELL_BIN}" ]]; then
    echo "ERROR: trace_processor_shell binary was not downloaded into ${XDG_DATA_HOME}/perfetto/prebuilts." >&2
    exit 1
fi

install -m 0755 "${SHELL_BIN}" /usr/local/bin/trace_processor_shell
trace_processor_shell --version
