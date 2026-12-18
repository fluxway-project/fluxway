# Fluxway Docker Images

[中文说明](README_zh.md)

The `docker/` directory uses a layered BuildKit architecture built around a
single generic base definition (`Dockerfile.base`) and shared helper scripts
(`docker/scripts/`). Scenario-specific Dockerfiles inherit from the shared
foundation without duplicating OS setup, mirror configuration, CUDA detection,
or Fluxway wheel installation logic.

## Layering architecture

```mermaid
flowchart TD
    U_CPU["python:3.12-slim"] --> F_CPU["Dockerfile.base (foundation)<br/>foundation-cpu"]
    U_JAX["ghcr.io/nvidia/jax:maxtext-2026-11-11"] --> F_JAX["Dockerfile.base (foundation)<br/>foundation-jax"]
    U_TORCH["nvcr.io/nvidia/pytorch:26.07-py3"] --> F_TORCH["Dockerfile.base (foundation)<br/>foundation-torch"]

    F_CPU --> R_BASE["Dockerfile.base (runtime)<br/>fluxway:base"]
    F_CPU --> R_DEV["Dockerfile.dev<br/>fluxway:dev"]
    F_JAX --> D_JAX["Dockerfile.jax (jax-deps)<br/>jax-deps"]
    D_JAX --> R_JAX["Dockerfile.jax (runtime)<br/>fluxway:jax"]
    D_JAX --> R_REC["Dockerfile.recommendation<br/>fluxway:recommendation"]
    F_TORCH --> R_TORCH["Dockerfile.torch (runtime)<br/>fluxway:torch"]
```

Why `foundation` and `*-deps` stages are separated from Fluxway wheel
installation: Fluxway's Python source tree is bind-mounted only in the final
`runtime` stage (`--mount=type=bind`), so editing Fluxway source code never
invalidates cached OS, Perfetto, Ray, JAX, PyTorch, or RAPIDS layers.

## Scenarios

| Target / File | Purpose | Key contents |
| --- | --- | --- |
| `Dockerfile.base` (`base`) | Minimal general-purpose Fluxway core image | Parameterized `BASE_IMAGE`, APT/pip mirror setup, common tools, helper scripts, Fluxway core wheel |
| `Dockerfile.dev` (`dev`) | CPU development and testing | `foundation-cpu` + `g++` + Perfetto `trace_processor_shell` + `fluxway[jax,torch,profiler,visualization]` + `lint,test,build` groups |
| `ci` | Continuous integration | Adds `sparse_embedding[pylance]` and PyArrow to `dev`, omitting the standalone Perfetto CLI |
| `Dockerfile.jax` (`jax`) | JAX GPU training and profiling | `foundation-jax` + Perfetto CLI + `chex`, `flax`, `grain`, `ray[all]`, `tyro` + `fluxway[jax,profiler,visualization,cuda*]` |
| `Dockerfile.torch` (`torch`) | PyTorch GPU training and profiling | `foundation-torch` + Perfetto CLI + `ray[all]`, `tyro` + `fluxway[torch,profiler,visualization,cuda*]` |
| `Dockerfile.recommendation` (`recommendation`) | Recommendation training, sparse embedding, data lake, and RAPIDS GPU ETL | `jax-deps` + `pylance`, `pyiceberg`, `boto3`, `minio`, `s3fs`, `vortex-data`, CUDA-matched `cudf`/`rmm` + `fluxway[jax,recommendation,profiler,visualization,cuda*]` (`sparse_embedding[pylance]`) |

## Build with Docker Buildx Bake (recommended)

Run commands from the repository root:

```bash
# Build minimal core image
docker buildx bake -f docker/docker-bake.hcl base

# Build CPU development / CI image
docker buildx bake -f docker/docker-bake.hcl dev

# Build JAX GPU image
docker buildx bake -f docker/docker-bake.hcl jax

# Build PyTorch GPU image
docker buildx bake -f docker/docker-bake.hcl torch

# Build recommendation + sparse embedding + RAPIDS image
docker buildx bake -f docker/docker-bake.hcl recommendation
```

Override mirrors, upstream base images, or tags via environment variables:

```bash
APT_MIRROR=mirrors.tuna.tsinghua.edu.cn \
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
PIP_EXTRA_INDEX_URL=https://pypi.org/simple \
TAG=v0.1.0 \
docker buildx bake -f docker/docker-bake.hcl jax
```

`sparse_embedding` is installed from GitHub Releases of
`fluxway-project/sparse_embedding` (`SPARSE_EMBEDDING_TAG=nightly` by default,
matching the container's Python ABI and architecture). For air-gapped or
internal mirrors, pass `SPARSE_EMBEDDING_WHEEL_URL` directly.

## CPU tests

CI, nightly builds and releases use the same test image for Python 3.12
through 3.14. Run these commands from the repository root to reproduce the
Python 3.12 job with CPU PyTorch and JAX.

```bash
export CPU_UPSTREAM_IMAGE=python:3.12-slim TAG=py3.12
docker buildx bake -f docker/docker-bake.hcl --load ci
docker run --rm --shm-size=1g -v "$PWD:/workspace" "fluxway:ci-$TAG" \
  python -m pytest -ra --strict-markers --strict-config --junitxml=tmp/test-results.xml
```

The `ci` target requires a `sparse_embedding` wheel for the selected Python
version and CPU architecture. If the release lacks that build, set
`SPARSE_EMBEDDING_WHEEL_URL` before building. For a local wheel in the build
context, use `file:///tmp/fluxway-src/<filename>.whl`.

## Cloud-native & security design

- **PID 1 signal handling**: `Dockerfile.base` sets `ENTRYPOINT ["/usr/bin/tini", "--"]` so `SIGTERM` forwarding and zombie reaping work cleanly in Kubernetes and Ray pods (KubeRay `command:` overrides `ENTRYPOINT` cleanly when needed).
- **Non-root arbitrary UID compatibility**: `/etc/pip.conf` is configured globally (`0644`), and `/workspace` uses group-root `g=u` permissions for Kubernetes / OpenShift non-root pods.
- **Zero baked secrets or caches**: `configure-pip.sh` rejects URLs containing embedded credentials (`user:pass@host`), and pip uses ephemeral BuildKit cache mounts (`--mount=type=cache,target=/root/.cache/pip`) so caches never enter image layers.
- **OCI metadata**: Standard `org.opencontainers.image.*` labels are attached via `Dockerfile.*` and `docker-bake.hcl` (`OCI_VERSION`, `OCI_REVISION`).

## Private / corporate overrides

`.gitignore` enforces a **default-deny allowlist** on `docker/*`: only tracked public files are allowed in Git, while any private Dockerfile, certificate, or override file (such as `docker/docker-bake.override.hcl` or `docker/private/`) is automatically ignored.

To customize registries, mirrors, or private scenario Dockerfiles without touching tracked files:

```bash
cp docker/docker-bake.override.hcl.example docker/docker-bake.override.hcl
# Edit docker/docker-bake.override.hcl and place private Dockerfiles under docker/private/

docker buildx bake \
  -f docker/docker-bake.hcl \
  -f docker/docker-bake.override.hcl \
  recommendation
```

For authenticated private registries or PyPI indexes, pass credentials with BuildKit secrets (`--mount=type=secret`) rather than `ARG`, `ENV`, or `pip.conf`.

## Build with plain `docker build`

Every Dockerfile can also be built step-by-step without `bake`:

```bash
# 1. Build a foundation image for the desired upstream base
docker build -f docker/Dockerfile.base --target foundation \
  --build-arg BASE_IMAGE=ghcr.io/nvidia/jax:maxtext-2026-11-11 \
  -t fluxway:foundation-jax .

# 2. Build the JAX GPU image on top of that foundation
docker build -f docker/Dockerfile.jax \
  --build-arg FLUXWAY_BASE_IMAGE=fluxway:foundation-jax \
  -t fluxway:jax .

# 3. (Optional) Build the recommendation image on top of jax-deps
docker build -f docker/Dockerfile.jax --target jax-deps \
  --build-arg FLUXWAY_BASE_IMAGE=fluxway:foundation-jax \
  -t fluxway:jax-deps .

docker build -f docker/Dockerfile.recommendation \
  --build-arg FLUXWAY_JAX_DEPS_IMAGE=fluxway:jax-deps \
  -t fluxway:recommendation .
```
