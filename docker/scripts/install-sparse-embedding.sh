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

if [[ -z "${WHEEL_URL}" ]]; then
    WHEEL_URL="$(
        python3 - "${REPO}" "${TAG}" <<'PY'
import json
import platform
import sys
import urllib.request

repo, tag = sys.argv[1], sys.argv[2]
py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
arch = platform.machine()
suffix = f"-{py_tag}-{py_tag}-linux_{arch}.whl"

api_url = f"https://api.github.com/repos/{repo}/releases/tags/{tag}"
req = urllib.request.Request(
    api_url,
    headers={"Accept": "application/vnd.github+json", "User-Agent": "fluxway-docker"},
)
with urllib.request.urlopen(req, timeout=30) as resp:
    release = json.loads(resp.read().decode("utf-8"))

for asset in release.get("assets", []):
    name = asset.get("name", "")
    if name.startswith("sparse_embedding-") and name.endswith(suffix):
        print(asset["browser_download_url"])
        sys.exit(0)

available = [a.get("name", "") for a in release.get("assets", [])]
raise SystemExit(
    f"ERROR: No sparse_embedding wheel matching '*{suffix}' in {repo}@{tag}. "
    f"Available assets: {available}"
)
PY
    )"
fi

WORK_DIR="$(mktemp -d /tmp/sparse-embedding-wheel.XXXXXX)"
trap 'rm -rf "${WORK_DIR}"' EXIT

WHEEL_NAME="$(basename "${WHEEL_URL%%\?*}")"
if [[ "${WHEEL_NAME}" != *.whl ]]; then
    echo "ERROR: Resolved sparse_embedding URL does not point to a .whl file: ${WHEEL_URL}" >&2
    exit 1
fi

WHEEL_PATH="${WORK_DIR}/${WHEEL_NAME}"
curl -fsSL "${WHEEL_URL}" -o "${WHEEL_PATH}"

SPEC="${WHEEL_PATH}"
if [[ -n "${EXTRAS}" ]]; then
    SPEC="${WHEEL_PATH}[${EXTRAS}]"
fi

python3 -m pip install --upgrade "${SPEC}"
python3 -I -c "import sparse_embedding"
