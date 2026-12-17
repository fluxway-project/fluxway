variable "IMAGE_PREFIX" {
  default = "fluxway"
}

variable "TAG" {
  default = "latest"
}

variable "OCI_VERSION" {
  default = "dev"
}

variable "OCI_REVISION" {
  default = ""
}

variable "APT_MIRROR" {
  default = ""
}

variable "PIP_INDEX_URL" {
  default = "https://pypi.org/simple"
}

variable "PIP_EXTRA_INDEX_URL" {
  default = ""
}

variable "PIP_MIRROR" {
  default = ""
}

variable "CPU_UPSTREAM_IMAGE" {
  default = "python:3.12-slim"
}

variable "JAX_UPSTREAM_IMAGE" {
  default = "ghcr.io/nvidia/jax:maxtext-2026-11-11"
}

variable "TORCH_UPSTREAM_IMAGE" {
  default = "nvcr.io/nvidia/pytorch:26.07-py3"
}

variable "SPARSE_EMBEDDING_TAG" {
  default = "nightly"
}

variable "SPARSE_EMBEDDING_WHEEL_URL" {
  default = ""
}

group "default" {
  targets = ["base", "dev"]
}

group "all" {
  targets = ["base", "dev", "jax", "torch", "recommendation"]
}

# ---------------------------------------------------------------------------
# Shared OCI metadata target
# ---------------------------------------------------------------------------
target "_oci-metadata" {
  labels = {
    "org.opencontainers.image.version"  = OCI_VERSION
    "org.opencontainers.image.revision" = OCI_REVISION
  }
}

# ---------------------------------------------------------------------------
# Foundation targets (Dockerfile.base --target foundation)
# ---------------------------------------------------------------------------
target "_foundation-common" {
  context    = "."
  dockerfile = "docker/Dockerfile.base"
  target     = "foundation"
  args = {
    APT_MIRROR          = APT_MIRROR
    PIP_INDEX_URL       = PIP_INDEX_URL
    PIP_EXTRA_INDEX_URL = PIP_EXTRA_INDEX_URL
    PIP_MIRROR          = PIP_MIRROR
  }
}

target "foundation-cpu" {
  inherits = ["_foundation-common"]
  args = {
    BASE_IMAGE = CPU_UPSTREAM_IMAGE
  }
}

target "foundation-jax" {
  inherits = ["_foundation-common"]
  args = {
    BASE_IMAGE = JAX_UPSTREAM_IMAGE
  }
}

target "foundation-torch" {
  inherits = ["_foundation-common"]
  args = {
    BASE_IMAGE = TORCH_UPSTREAM_IMAGE
  }
}

# ---------------------------------------------------------------------------
# Intermediate dependency target shared by jax and recommendation
# ---------------------------------------------------------------------------
target "jax-deps" {
  context    = "."
  dockerfile = "docker/Dockerfile.jax"
  target     = "jax-deps"
  contexts = {
    fluxway-base = "target:foundation-jax"
  }
}

# ---------------------------------------------------------------------------
# Final scenario images
# ---------------------------------------------------------------------------
target "base" {
  inherits = ["foundation-cpu", "_oci-metadata"]
  target   = "runtime"
  tags     = ["${IMAGE_PREFIX}:base-${TAG}"]
}

target "dev" {
  inherits   = ["_oci-metadata"]
  context    = "."
  dockerfile = "docker/Dockerfile.dev"
  target     = "dev"
  contexts = {
    fluxway-base = "target:foundation-cpu"
  }
  tags = ["${IMAGE_PREFIX}:dev-${TAG}"]
}

target "_sparse" {
  args = {
    SPARSE_EMBEDDING_TAG       = SPARSE_EMBEDDING_TAG
    SPARSE_EMBEDDING_WHEEL_URL = SPARSE_EMBEDDING_WHEEL_URL
  }
}

target "ci" {
  inherits = ["dev", "_sparse"]
  target   = "ci"
  args = {
    INSTALL_PERFETTO_CLI = "false"
  }
  tags = ["${IMAGE_PREFIX}:ci-${TAG}"]
}

target "jax" {
  inherits   = ["_oci-metadata"]
  context    = "."
  dockerfile = "docker/Dockerfile.jax"
  target     = "runtime"
  contexts = {
    fluxway-base = "target:foundation-jax"
  }
  tags = ["${IMAGE_PREFIX}:jax-${TAG}"]
}

target "torch" {
  inherits   = ["_oci-metadata"]
  context    = "."
  dockerfile = "docker/Dockerfile.torch"
  target     = "runtime"
  contexts = {
    fluxway-base = "target:foundation-torch"
  }
  tags = ["${IMAGE_PREFIX}:torch-${TAG}"]
}

target "recommendation" {
  inherits   = ["_oci-metadata", "_sparse"]
  context    = "."
  dockerfile = "docker/Dockerfile.recommendation"
  target     = "recommendation"
  contexts = {
    fluxway-jax-deps = "target:jax-deps"
  }
  tags = ["${IMAGE_PREFIX}:recommendation-${TAG}"]
}
