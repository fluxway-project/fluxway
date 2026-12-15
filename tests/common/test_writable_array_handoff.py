import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from fluxway.common.tensor.backend import prepare_dlpack_input


class _CudaArray:
    __cuda_array_interface__ = {
        "shape": (1,),
        "typestr": "<f4",
        "data": (16, True),
        "version": 3,
    }


@pytest.fixture
def cupy_adoption(monkeypatch):
    module = ModuleType("cupy")
    monkeypatch.setitem(sys.modules, "cupy", module)
    return module, _CudaArray()


@pytest.mark.parametrize("error_type", [RuntimeError, ValueError])
def test_cuda_adoption_errors_propagate(cupy_adoption, error_type):
    module, source = cupy_adoption
    error = error_type("CUDA adoption failed")
    attempts = []

    def fail(view, *, copy):
        attempts.append(view)
        raise error

    module.array = fail

    with pytest.raises(error_type, match="CUDA adoption failed") as caught:
        prepare_dlpack_input(source)

    assert caught.value is error
    assert len(attempts) == 1


def test_cuda_adoption_requires_its_backend(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)

    with pytest.raises(ModuleNotFoundError, match="cupy"):
        prepare_dlpack_input(_CudaArray())


@pytest.mark.parametrize("numpy_input", [False, True])
def test_cpu_and_other_inputs_do_not_require_cupy(monkeypatch, numpy_input):
    monkeypatch.setitem(sys.modules, "cupy", None)
    source = (
        np.arange(4)
        if numpy_input
        else SimpleNamespace(flags=SimpleNamespace(writeable=False))
    )
    if numpy_input:
        source.flags.writeable = False

    result = prepare_dlpack_input(source)

    if numpy_input:
        assert result.flags.writeable
        assert not np.shares_memory(source, result)
    else:
        assert result is source


def test_cuda_readonly_export_requires_private_copy(cupy_adoption):
    module, source = cupy_adoption
    private = object()

    def array(view, *, copy):
        assert view is source
        assert view.__cuda_array_interface__["data"] == (16, True)
        assert copy is True
        return private

    module.array = array
    assert prepare_dlpack_input(source) is private


def test_force_writable_exempts_gpu_jax_array_without_cupy(monkeypatch):
    from fluxway.common.tensor.dlpack import force_writable, is_jax_array

    monkeypatch.setitem(sys.modules, "cupy", None)

    class _FakeGpuJaxArray:
        __cuda_array_interface__ = {
            "shape": (2,),
            "typestr": "<f4",
            "data": (32, True),
            "version": 3,
        }

        def __jax_array__(self):
            return self

    arr = _FakeGpuJaxArray()
    assert is_jax_array(arr) is True
    assert force_writable(arr) is arr


def test_ensure_dlpack_compatible_ndarray_wraps_readonly_on_numpy126(monkeypatch):
    from fluxway.common.tensor import dlpack as dlpack_mod

    monkeypatch.setattr(dlpack_mod, "_NUMPY_DLPACK_PARAMS", frozenset({"stream"}))
    arr = np.arange(4, dtype=np.float32)
    arr.setflags(write=False)
    wrapped = dlpack_mod.ensure_dlpack_compatible_ndarray(arr)
    assert isinstance(wrapped, dlpack_mod.DLPackCompatibleNDArray)


def test_encode_decode_ndarray_bytes_validation_and_cuda_releaser_noop():
    import asyncio
    from fluxway.common.tensor.cuda_lease import CudaStreamLeaseReleaser
    from fluxway.common.tensor.dlpack import decode_ndarray_bytes, encode_ndarray_bytes

    raw = np.arange(6, dtype=np.float32).reshape(2, 3)
    byte_view, dtype_name, shape, nbytes = encode_ndarray_bytes(raw)
    restored = decode_ndarray_bytes(
        byte_view, dtype_name, shape, expected_nbytes=nbytes
    )
    np.testing.assert_array_equal(restored, raw)

    with pytest.raises(ValueError, match="1-D uint8"):
        decode_ndarray_bytes(byte_view.reshape(2, -1), dtype_name, shape)
    with pytest.raises(ValueError, match="non-negative"):
        decode_ndarray_bytes(byte_view, dtype_name, (-1, 3))
    with pytest.raises(ValueError, match="byte length"):
        decode_ndarray_bytes(byte_view[:-1], dtype_name, shape)

    # Uninitialized singleton drain must be a safe no-op without spawning a thread.
    asyncio.run(CudaStreamLeaseReleaser.drain_default_if_initialized())
