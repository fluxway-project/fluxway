import contextlib
import os

import pytest

# Fluxway imports JAX transitively. Configure the test topology before that import.
os.environ.setdefault("JAX_NUM_CPU_DEVICES", "2")
os.environ.setdefault("RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO", "0")

from fluxway.common.ingestion import LayoutUnitDescriptor
from fluxway.common.tensor.backend import use_backend
from fluxway.control_plane.ingestion import (
    AlgebraicLayoutCompiler,
    TailLayoutMode,
    LayoutCompileRequest,
    AssignmentPolicy,
    RankDemand,
    ReaderGroupDemand,
    ReaderTopologyDescriptor,
)


@pytest.fixture(scope="session")
def jax_cpu_pair():
    jax = pytest.importorskip("jax")
    devices = jax.local_devices(backend="cpu")
    if len(devices) < 2:
        pytest.skip("two local JAX CPU devices required")
    return devices[:2]


@pytest.fixture
def numba_cpu_backend():
    with use_backend("numba_cpu"):
        yield


@pytest.fixture
def jax_cpu_device():
    jax = pytest.importorskip("jax")
    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        yield


@pytest.fixture
def jax_cpu_backend(jax_cpu_device):
    with use_backend("jax"):
        yield


@pytest.fixture
def hybrid_cpu_backend(jax_cpu_device):
    with use_backend("hybrid"):
        yield


@pytest.fixture
def optional_backend():
    @contextlib.contextmanager
    def _activate(backend_name: str):
        if backend_name == "jax":
            jax = pytest.importorskip("jax")
            with jax.default_device(jax.local_devices(backend="cpu")[0]):
                with use_backend("jax"):
                    yield
            return
        if backend_name == "torch":
            pytest.importorskip("torch")
        with use_backend(backend_name):
            yield

    return _activate


@pytest.fixture
def source_layout():
    def compile_layout(
        *,
        demands=(2, 2),
        cardinality=12,
        revision="r",
        epoch=0,
        start_step=0,
        terminal=True,
    ):
        return AlgebraicLayoutCompiler().compile(
            LayoutCompileRequest(
                source_identity="source",
                view_identity=revision,
                schema_digest="schema",
                lineage_digest=revision,
                units=(
                    LayoutUnitDescriptor(
                        "unit",
                        revision,
                        cardinality,
                        "rows",
                        "SplittableSpan",
                        "node",
                        "file",
                        0,
                        b"metadata",
                    ),
                ),
                topology=ReaderTopologyDescriptor(
                    sum(demands),
                    tuple(
                        ReaderGroupDemand(str(i), (RankDemand(str(i), n),))
                        for i, n in enumerate(demands)
                    ),
                ),
                tail_layout_mode=(
                    TailLayoutMode.REJECT_REMAINDER
                    if terminal
                    else TailLayoutMode.RETAIN_PENDING
                ),
                assignment_policy=AssignmentPolicy.default(),
            ),
            epoch=epoch,
            start_step=start_step,
        )

    return compile_layout
