# Fluxway Docker 镜像说明

[English](README.md)

`docker/` 目录采用基于 BuildKit 的分层架构：以通用的 `Dockerfile.base` 和共享脚本
`docker/scripts/` 作为单一事实来源（SSOT），各场景 Dockerfile 基于通用基础层按需扩展，
避免重复编写系统依赖、镜像源配置、CUDA 检测以及 Fluxway wheel 构建安装逻辑。

## 分层架构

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

将 `foundation` / `*-deps` 与最终的 Fluxway 安装阶段拆分后，源码仅在最后的 `runtime`
阶段通过 `--mount=type=bind` 临时挂载并构建 wheel，因此修改 Fluxway Python 代码不会导致
底层 OS、Perfetto、Ray、JAX、PyTorch 或 RAPIDS 缓存层失效。

## 场景清单

| 目标 / 文件 | 适用场景 | 主要内容 |
| --- | --- | --- |
| `Dockerfile.base`（`base`） | 通用最小核心镜像 | 参数化 `BASE_IMAGE`、APT/pip 镜像配置、基础系统工具、共享安装脚本、Fluxway 核心 wheel |
| `Dockerfile.dev`（`dev`） | CPU 开发与测试 | `foundation-cpu` + `g++` + Perfetto `trace_processor_shell` + `fluxway[jax,torch,profiler,visualization]` + `lint,test,build` 依赖组 |
| `ci` | 持续集成 | 在 `dev` 上安装 `sparse_embedding[pylance]` 和 PyArrow，省略独立 Perfetto CLI |
| `Dockerfile.jax`（`jax`） | JAX GPU 训练与性能分析 | `foundation-jax` + Perfetto CLI + `chex`、`flax`、`grain`、`ray[all]`、`tyro` + `fluxway[jax,profiler,visualization,cuda*]` |
| `Dockerfile.torch`（`torch`） | PyTorch GPU 训练与性能分析 | `foundation-torch` + Perfetto CLI + `ray[all]`、`tyro` + `fluxway[torch,profiler,visualization,cuda*]` |
| `Dockerfile.recommendation`（`recommendation`） | 推荐训练、Sparse Embedding、数据湖与 RAPIDS GPU ETL | `jax-deps` + `pylance`、`pyiceberg`、`boto3`、`minio`、`s3fs`、`vortex-data`、按 CUDA 版本匹配的 `cudf`/`rmm` + `fluxway[jax,recommendation,profiler,visualization,cuda*]`（包含 `sparse_embedding[pylance]`） |

## 使用 Docker Buildx Bake 构建（推荐）

在仓库根目录执行：

```bash
# 构建通用最小核心镜像
docker buildx bake -f docker/docker-bake.hcl base

# 构建 CPU 开发 / 测试镜像
docker buildx bake -f docker/docker-bake.hcl dev

# 构建 JAX GPU 镜像
docker buildx bake -f docker/docker-bake.hcl jax

# 构建 PyTorch GPU 镜像
docker buildx bake -f docker/docker-bake.hcl torch

# 构建推荐系统（含 sparse_embedding 与 RAPIDS）镜像
docker buildx bake -f docker/docker-bake.hcl recommendation
```

可通过环境变量覆盖镜像源、上游基础镜像或标签：

```bash
APT_MIRROR=mirrors.tuna.tsinghua.edu.cn \
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
PIP_EXTRA_INDEX_URL=https://pypi.org/simple \
TAG=v0.1.0 \
docker buildx bake -f docker/docker-bake.hcl jax
```

`sparse_embedding` 默认从 `fluxway-project/sparse_embedding` 的 GitHub Releases
按容器内 Python ABI 与架构自动匹配下载预编译 wheel（默认 `SPARSE_EMBEDDING_TAG=nightly`）；
内网或离线环境可通过 `SPARSE_EMBEDDING_WHEEL_URL` 直接指定镜像后的 wheel 地址。

## CPU 测试

持续集成、夜间构建和发布均使用同一测试镜像，覆盖 Python 3.12 至 3.14。
从仓库根目录执行以下命令可复现 Python 3.12 环境。镜像包含 CPU 版 PyTorch 和 JAX。

```bash
export CPU_UPSTREAM_IMAGE=python:3.12-slim TAG=py3.12
docker buildx bake -f docker/docker-bake.hcl --load ci
docker run --rm --shm-size=1g -v "$PWD:/workspace" "fluxway:ci-$TAG" \
  python -m pytest -ra --strict-markers --strict-config --junitxml=tmp/test-results.xml
```

`ci` 需要与 Python 版本及 CPU 架构匹配的 `sparse_embedding` wheel。
若发布包未覆盖目标架构，请在构建前设置 `SPARSE_EMBEDDING_WHEEL_URL`。
本地 wheel 可放在构建上下文中，通过 `file:///tmp/fluxway-src/<文件名>.whl` 引用。

## 云原生与安全设计

- **PID 1 信号转发与僵尸进程回收**：`Dockerfile.base` 使用 `ENTRYPOINT ["/usr/bin/tini", "--"]`，确保 Kubernetes / Ray 容器内正确转发 `SIGTERM` 并回收子进程（KubeRay 通过 `command:` 启动时可直接覆盖 `ENTRYPOINT`）。
- **非 root 任意 UID 兼容**：`configure-pip.sh` 通过 `--global` 写入全局可读的 `/etc/pip.conf`（`0644`），`/workspace` 设置为 `chgrp 0 && chmod g=u`，兼容 Kubernetes / OpenShift 随机非 root UID 运行策略。
- **零凭证与零缓存残留**：`configure-pip.sh` 会显式拒绝包含内嵌账号密码（`user:pass@host`）的 URL，防止凭证固化到镜像层；所有 `pip install` 均使用 BuildKit 临时缓存挂载（`--mount=type=cache,target=/root/.cache/pip`），兼顾构建速度与镜像精简。
- **标准 OCI 元数据**：通过 Dockerfile 与 `docker-bake.hcl` 统一注入 `org.opencontainers.image.*` 标准标签（支持 `OCI_VERSION`、`OCI_REVISION`）。

## 公司私有镜像与内网配置扩展

`.gitignore` 对 `docker/*` 采用**默认拒绝 + 显式白名单**策略：仅放行公共受控文件，所有私有 Dockerfile、证书或覆盖配置（如 `docker/docker-bake.override.hcl`、`docker/private/`、`docker/Dockerfile.corp`）均默认被 Git 忽略，避免误提交泄漏。

零侵入扩展方式（符合开闭原则，不修改任何公共追踪文件）：

```bash
cp docker/docker-bake.override.hcl.example docker/docker-bake.override.hcl
# 按内网环境编辑 docker/docker-bake.override.hcl，私有 Dockerfile 放在 docker/private/ 下

docker buildx bake \
  -f docker/docker-bake.hcl \
  -f docker/docker-bake.override.hcl \
  recommendation
```

如私有 PyPI 或镜像仓库需要认证，请使用 BuildKit `--mount=type=secret` 挂载临时凭证，不要写入 `ARG`、`ENV` 或 `pip.conf`。

## 使用原生 `docker build` 分步构建

每个 Dockerfile 也可以脱离 `bake` 独立按层构建：

```bash
# 1. 构建对应上游镜像的通用 foundation 层
docker build -f docker/Dockerfile.base --target foundation \
  --build-arg BASE_IMAGE=ghcr.io/nvidia/jax:maxtext-2026-11-11 \
  -t fluxway:foundation-jax .

# 2. 基于 foundation 层构建 JAX GPU 镜像
docker build -f docker/Dockerfile.jax \
  --build-arg FLUXWAY_BASE_IMAGE=fluxway:foundation-jax \
  -t fluxway:jax .

# 3. （可选）基于 jax-deps 构建推荐系统镜像
docker build -f docker/Dockerfile.jax --target jax-deps \
  --build-arg FLUXWAY_BASE_IMAGE=fluxway:foundation-jax \
  -t fluxway:jax-deps .

docker build -f docker/Dockerfile.recommendation \
  --build-arg FLUXWAY_JAX_DEPS_IMAGE=fluxway:jax-deps \
  -t fluxway:recommendation .
```
