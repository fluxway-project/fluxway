#!/usr/bin/env bash
set -euo pipefail

PIP_INDEX_URL="${PIP_INDEX_URL:-}"
PIP_EXTRA_INDEX_URL="${PIP_EXTRA_INDEX_URL:-${PIP_MIRROR:-}}"

if [[ -z "${PIP_INDEX_URL}" && -z "${PIP_EXTRA_INDEX_URL}" ]]; then
    exit 0
fi

TRUSTED_HOSTS="$(
    python3 - "${PIP_INDEX_URL}" "${PIP_EXTRA_INDEX_URL}" <<'PY'
import sys
from urllib.parse import urlparse

hosts = []
for raw in sys.argv[1:]:
    for token in raw.split():
        parsed = urlparse(token)
        if parsed.username is not None or parsed.password is not None:
            raise SystemExit(
                "ERROR: Refusing to bake URL credentials into /etc/pip.conf; "
                "use BuildKit --mount=type=secret (e.g. netrc/pip.conf) instead."
            )
        host = parsed.hostname
        if host and host not in hosts:
            hosts.append(host)
print(" ".join(hosts))
PY
)"

if [[ -n "${PIP_INDEX_URL}" ]]; then
    python3 -m pip config --global set global.index-url "${PIP_INDEX_URL}"
fi

if [[ -n "${PIP_EXTRA_INDEX_URL}" && "${PIP_EXTRA_INDEX_URL}" != "${PIP_INDEX_URL}" ]]; then
    python3 -m pip config --global set global.extra-index-url "${PIP_EXTRA_INDEX_URL}"
fi

if [[ -n "${TRUSTED_HOSTS}" ]]; then
    python3 -m pip config --global set global.trusted-host "${TRUSTED_HOSTS}"
fi

if [[ -f /etc/pip.conf ]]; then
    chmod 0644 /etc/pip.conf
fi
