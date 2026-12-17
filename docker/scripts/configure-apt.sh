#!/usr/bin/env bash
set -euo pipefail

chmod 1777 /tmp

APT_MIRROR="${1:-${APT_MIRROR:-}}"
if [[ -z "${APT_MIRROR}" ]]; then
    exit 0
fi

updated=0

if [[ -f /etc/apt/sources.list.d/ubuntu.sources ]]; then
    sed -i -E "s@https?://(archive|security)\.ubuntu\.com/ubuntu/?@http://${APT_MIRROR}/ubuntu/@g" \
        /etc/apt/sources.list.d/ubuntu.sources
    updated=1
fi

if [[ -f /etc/apt/sources.list.d/debian.sources ]]; then
    sed -i -E "s@https?://(deb|security)\.debian\.org/debian(-security)?/?@http://${APT_MIRROR}/debian\2/@g" \
        /etc/apt/sources.list.d/debian.sources
    updated=1
fi

if [[ -f /etc/apt/sources.list ]]; then
    sed -i -E \
        -e "s@https?://(archive|security)\.ubuntu\.com/ubuntu/?@http://${APT_MIRROR}/ubuntu/@g" \
        -e "s@https?://(deb|security)\.debian\.org/debian(-security)?/?@http://${APT_MIRROR}/debian\2/@g" \
        /etc/apt/sources.list
    updated=1
fi

if [[ "${updated}" -eq 0 ]]; then
    echo "ERROR: APT_MIRROR='${APT_MIRROR}' was requested, but no supported APT sources file was found." >&2
    exit 1
fi
