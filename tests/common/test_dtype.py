"""Unit tests for canonical dtype registry and zero-leak DLPack v0.8/v1.0 bridge."""

from __future__ import annotations

import gc
import pickle

import ml_dtypes
import numpy as np
import pytest

from fluxway.common.tensor.dlpack import (
    _EXPORT_REGISTRY,
    DLPackCompatibleNDArray,
    DLPackObject,
    _adopt_dlpack_cpu,
    as_native_zerocopy,
    ensure_cpu_serializable,
    ensure_dlpack_compatible_ndarray,
    force_writable,
    numpy_to_torch_cpu_zerocopy,
    prepare_dlpack_input,
    torch_from_dlpack,
    torch_to_dlpack,
)
from fluxway.common.tensor.dtype import (
    DLDeviceType,
    DTypeRegistry,
    DTypeSpec,
    PayloadDType,
    is_gpu_device_type,
)


def _sample_array(spec: DTypeSpec) -> np.ndarray:
    dt = spec.numpy_dtype
    if spec.is_bool:
        return np.array([True, False, True, False], dtype=dt)
    if spec.is_complex:
        return np.array([1.5 - 2.0j, 0.0 + 3.25j, -4.5 + 0.0j, 2.0 + 1.0j], dtype=dt)
    if spec.is_unsigned_int:
        return np.array([0, 1, 7, 127], dtype=dt)
    if spec.is_signed_int:
        return np.array([-5, 0, 1, 42], dtype=dt)
    if spec.name == "float8_e8m0fnu":
        return np.array([1.0, 2.0, 4.0, 8.0], dtype=dt)
    return np.array([0.0, 1.0, 2.0, 4.0], dtype=dt)


@pytest.mark.parametrize("spec", DTypeRegistry.all_specs, ids=lambda spec: spec.name)
def test_dtype_registry_bidirectional_mappings(spec: DTypeSpec):
    assert DTypeRegistry.from_wire_code(int(spec.wire_code)) is spec
    assert DTypeRegistry.from_wire_code(spec.wire_code) is spec
    assert DTypeRegistry.from_dlpack_dtype(*spec.dl_triple) is spec
    assert DTypeRegistry.resolve(spec) is spec
    assert DTypeRegistry.resolve(spec.wire_code) is spec
    assert DTypeRegistry.resolve(spec.numpy_dtype) is spec
    assert DTypeRegistry.resolve(spec.numpy_dtype.type) is spec
    assert DTypeRegistry.resolve(spec.name) is spec
    assert DTypeRegistry.resolve(f"np.{spec.name}") is spec
    assert DTypeRegistry.resolve(f"torch.{spec.name}") is spec
    assert DTypeRegistry.to_numpy_dtype(spec.name) == spec.numpy_dtype
    assert DTypeRegistry.needs_dlpack_wrapper(spec.numpy_dtype) is (
        not spec.numpy_native_dlpack
    )
    assert DTypeRegistry.is_numba_supported(spec.numpy_dtype) is spec.numba_supported


def test_dtype_registry_rejects_invalid_subbyte_and_non_native_byteorder():
    for invalid in (
        1,
        True,
        "int4",
        "uint4",
        "float4_e2m1fn",
        "complex32",
        np.dtype(">i4"),
        np.dtype(">f4"),
        np.dtype("object"),
        np.dtype("U4"),
    ):
        with pytest.raises(TypeError):
            DTypeRegistry.resolve(invalid)

    for subbyte_name in ("int4", "uint4", "float4_e2m1fn"):
        scalar = getattr(ml_dtypes, subbyte_name, None)
        if scalar is not None:
            with pytest.raises(TypeError):
                DTypeRegistry.resolve(scalar)

    with pytest.raises(TypeError, match="lanes=2"):
        DTypeRegistry.from_dlpack_dtype(0, 32, 2)
    with pytest.raises(ValueError, match="Unsupported transport payload dtype code"):
        DTypeRegistry.from_wire_code(999)
    with pytest.raises(TypeError, match="must be int"):
        DTypeRegistry.from_wire_code(True)  # type: ignore[arg-type]


def test_dtype_registry_promotion_and_sentinel_helpers():
    assert DTypeRegistry.cumsum_output_dtype(np.bool_) == np.dtype(np.int64)
    assert DTypeRegistry.cumsum_output_dtype(np.int8) == np.dtype(np.int64)
    assert DTypeRegistry.cumsum_output_dtype(np.int16) == np.dtype(np.int64)
    assert DTypeRegistry.cumsum_output_dtype(np.int32) == np.dtype(np.int64)
    assert DTypeRegistry.cumsum_output_dtype(np.int64) == np.dtype(np.int64)
    assert DTypeRegistry.cumsum_output_dtype(np.uint8) == np.dtype(np.uint64)
    assert DTypeRegistry.cumsum_output_dtype(np.uint16) == np.dtype(np.uint64)
    assert DTypeRegistry.cumsum_output_dtype(np.uint32) == np.dtype(np.uint64)
    assert DTypeRegistry.cumsum_output_dtype(np.uint64) == np.dtype(np.uint64)
    assert DTypeRegistry.cumsum_output_dtype(np.float32) == np.dtype(np.float32)
    assert DTypeRegistry.cumsum_output_dtype(np.complex64) == np.dtype(np.complex64)

    assert DTypeRegistry.bincount_weight_output_dtype(np.uint8) == np.dtype(np.float64)
    assert DTypeRegistry.bincount_weight_output_dtype(np.bool_) == np.dtype(np.float64)
    assert DTypeRegistry.bincount_weight_output_dtype(np.float32) == np.dtype(
        np.float32
    )
    with pytest.raises(TypeError, match="complex"):
        DTypeRegistry.bincount_weight_output_dtype(np.complex64)

    assert DTypeRegistry.max_integer_sentinel(np.int8) == 127
    assert DTypeRegistry.max_integer_sentinel(np.uint8) == 255
    assert DTypeRegistry.max_integer_sentinel(np.int32) == 2147483647
    assert DTypeRegistry.max_integer_sentinel(np.uint64) == (1 << 64) - 1
    with pytest.raises(TypeError, match="integer dtype"):
        DTypeRegistry.max_integer_sentinel(np.float32)

    assert is_gpu_device_type(DLDeviceType.CUDA)
    assert is_gpu_device_type(DLDeviceType.ROCM)
    assert not is_gpu_device_type(DLDeviceType.CPU)
    assert PayloadDType.UINT8 == 12
    assert PayloadDType.COMPLEX64 == 14


def test_dlpack_compatible_ndarray_v08_v10_lifecycle_zero_leak():
    def _exercise() -> None:
        for dtype_name in ("bfloat16", "float8_e4m3fn", "float8_e5m2"):
            spec = DTypeRegistry.resolve(dtype_name)
            arr = ensure_dlpack_compatible_ndarray(_sample_array(spec))
            assert isinstance(arr, DLPackCompatibleNDArray)

            # Unconsumed v0.8 & v1.0 capsules are reclaimed by capsule destructor.
            for _ in range(150):
                _ = arr.__dlpack__(max_version=None)
                _ = arr.__dlpack__(max_version=(1, 0))

            # Consumed v0.8 & v1.0 capsules invoke deleter when owner drops.
            for _ in range(150):
                a08 = _adopt_dlpack_cpu(arr.__dlpack__(max_version=None))
                a10 = _adopt_dlpack_cpu(arr.__dlpack__(max_version=(1, 0)))
                assert a08.dtype == spec.numpy_dtype
                assert a10.dtype == spec.numpy_dtype
                np.testing.assert_array_equal(a08.view(np.uint8), arr.view(np.uint8))
                np.testing.assert_array_equal(a10.view(np.uint8), arr.view(np.uint8))

            # Readonly array: v0.8 rejects without copy=True; v1.0 preserves readonly.
            ro = np.frombuffer(arr.tobytes(), dtype=spec.numpy_dtype).view(
                DLPackCompatibleNDArray
            )
            with pytest.raises(BufferError, match="v0.8"):
                ro.__dlpack__(max_version=None)
            ro_v10 = _adopt_dlpack_cpu(ro.__dlpack__(max_version=(1, 0)))
            assert not ro_v10.flags.writeable
            assert ro_v10.dtype == spec.numpy_dtype
            np.testing.assert_array_equal(ro_v10.view(np.uint8), arr.view(np.uint8))

            # copy=True produces independent buffer.
            copied = _adopt_dlpack_cpu(ro.__dlpack__(max_version=None, copy=True))
            assert copied.flags.writeable
            assert copied.ctypes.data != ro.ctypes.data

            # Wrong device raises BufferError.
            with pytest.raises(BufferError, match="DLPack device"):
                arr.__dlpack__(dl_device=(int(DLDeviceType.CUDA), 0))

    _exercise()
    gc.collect()
    gc.collect()
    assert len(_EXPORT_REGISTRY) == 0


def test_force_writable_preserves_bfloat16_and_fp8_dtypes_and_edge_shapes():
    for dtype_name in ("bfloat16", "float8_e4m3fn", "uint8", "complex64"):
        spec = DTypeRegistry.resolve(dtype_name)
        src = _sample_array(spec)
        ro_view = np.frombuffer(src.tobytes(), dtype=spec.numpy_dtype)
        assert not ro_view.flags.writeable

        writable = force_writable(ro_view)
        assert writable.flags.writeable
        assert writable.dtype == spec.numpy_dtype
        np.testing.assert_array_equal(writable.view(np.uint8), src.view(np.uint8))

        for edge in (
            np.empty((0,), dtype=spec.numpy_dtype),
            np.empty((0, 3), dtype=spec.numpy_dtype),
            np.array(1, dtype=spec.numpy_dtype),
            np.arange(12, dtype=np.uint8)
            .reshape(3, 4)
            .astype(spec.numpy_dtype)[::2, 1::2],
        ):
            adopted = _adopt_dlpack_cpu(prepare_dlpack_input(edge))
            assert adopted.dtype == spec.numpy_dtype
            assert adopted.shape == edge.shape
            if edge.size > 0:
                np.testing.assert_array_equal(
                    np.ascontiguousarray(adopted).view(np.uint8),
                    np.ascontiguousarray(edge).view(np.uint8),
                )

    gc.collect()
    assert len(_EXPORT_REGISTRY) == 0


def test_cross_framework_dlpack_roundtrip_all_registered_dtypes():
    jax = pytest.importorskip("jax")
    jdlpack = pytest.importorskip("jax.dlpack")
    jnp = pytest.importorskip("jax.numpy")
    torch = pytest.importorskip("torch")

    def _run() -> None:
        with jax.enable_x64():
            for spec in DTypeRegistry.all_specs:
                arr = ensure_dlpack_compatible_ndarray(_sample_array(spec))

                j_arr = jdlpack.from_dlpack(prepare_dlpack_input(arr))
                assert j_arr.dtype == spec.numpy_dtype
                j_back = as_native_zerocopy(j_arr)
                assert j_back.dtype == spec.numpy_dtype
                np.testing.assert_array_equal(j_back.view(np.uint8), arr.view(np.uint8))

                if spec.torch_attr is not None and hasattr(torch, spec.torch_attr):
                    tdt = getattr(torch, spec.torch_attr)
                    t_arr = numpy_to_torch_cpu_zerocopy(arr, torch)
                    assert t_arr.dtype == tdt
                    assert t_arr.data_ptr() == arr.ctypes.data

                    t_from_jax = torch_from_dlpack(jnp.asarray(arr), torch)
                    assert t_from_jax.dtype == tdt
                    cap = torch_to_dlpack(t_from_jax)
                    j_from_torch = jdlpack.from_dlpack(DLPackObject(cap))
                    assert j_from_torch.dtype == spec.numpy_dtype
                    np.testing.assert_array_equal(
                        np.asarray(j_from_torch).view(np.uint8), arr.view(np.uint8)
                    )

                    ser = ensure_cpu_serializable(t_arr)
                    assert ser.dtype == spec.numpy_dtype
                    restored = pickle.loads(pickle.dumps(ser))
                    assert restored.dtype == spec.numpy_dtype
                    np.testing.assert_array_equal(
                        restored.view(np.uint8), arr.view(np.uint8)
                    )

        t_grad = torch.tensor([1.0, 2.0], dtype=torch.bfloat16, requires_grad=True)
        ser_grad = ensure_cpu_serializable(t_grad)
        assert ser_grad.dtype == np.dtype(ml_dtypes.bfloat16)

    _run()
    gc.collect()
    gc.collect()
    assert len(_EXPORT_REGISTRY) == 0


def test_dtype_registry_rejects_none_without_poisoning_cache():
    with pytest.raises(TypeError, match="Unsupported tensor dtype value None"):
        DTypeRegistry.resolve(None)
    with pytest.raises(TypeError, match="Unsupported tensor dtype value None"):
        DTypeRegistry.resolve(None)


def test_chained_custom_dlpack_export_adopt_has_no_deadlock_or_leak():
    ml_dtypes = pytest.importorskip("ml_dtypes")

    def _chain() -> None:
        base = ensure_dlpack_compatible_ndarray(
            np.array([1.0, 2.5, -4.0], dtype=ml_dtypes.bfloat16)
        )
        assert isinstance(base, DLPackCompatibleNDArray)
        adopted1 = _adopt_dlpack_cpu(base.__dlpack__(max_version=(1, 0)))
        assert isinstance(adopted1, DLPackCompatibleNDArray)
        adopted2 = _adopt_dlpack_cpu(adopted1.__dlpack__(max_version=(1, 0)))
        assert isinstance(adopted2, DLPackCompatibleNDArray)
        adopted3 = _adopt_dlpack_cpu(adopted2.__dlpack__(max_version=None))
        np.testing.assert_array_equal(adopted3.view(np.uint8), base.view(np.uint8))

    _chain()
    assert len(_EXPORT_REGISTRY) == 0


def test_dlpack_v10_readonly_adoption_and_copied_flag_and_zero_copy_serialize():
    ml_dtypes = pytest.importorskip("ml_dtypes")
    from fluxway.common.tensor.dlpack import (
        _DLPACK_FLAG_IS_COPIED,
        _DLPACK_FLAG_READ_ONLY,
        _DLManagedTensorVersioned,
        _inspect_capsule,
    )

    arr = ensure_dlpack_compatible_ndarray(
        np.array([1.0, 2.0], dtype=ml_dtypes.bfloat16)
    )
    ser = ensure_cpu_serializable(arr)
    assert ser.ctypes.data == arr.ctypes.data

    ro = arr.view()
    assert isinstance(ro, DLPackCompatibleNDArray)
    ro.flags.writeable = False
    adopted_ro = _adopt_dlpack_cpu(ro)
    assert not adopted_ro.flags.writeable
    np.testing.assert_array_equal(adopted_ro.view(np.uint8), arr.view(np.uint8))

    cap_copied = ro.__dlpack__(max_version=(1, 0), copy=True)
    ptr, _, is_versioned, readonly = _inspect_capsule(cap_copied)
    assert is_versioned
    assert not readonly
    managed = _DLManagedTensorVersioned.from_address(ptr)
    assert bool(managed.flags & _DLPACK_FLAG_IS_COPIED)
    assert not bool(managed.flags & _DLPACK_FLAG_READ_ONLY)
    del cap_copied, managed, adopted_ro, ro, ser, arr
    gc.collect()
    gc.collect()
    assert len(_EXPORT_REGISTRY) == 0


def test_dlpack_ndarray_unwraps_on_native_cast_for_numba_kernels():
    from fluxway.common.tensor.backend import HybridBackend

    hb = HybridBackend(default_device="cpu", enable_numba_jit=True)
    bf = hb.zeros((8,), dtype="bfloat16")
    assert isinstance(bf, DLPackCompatibleNDArray)

    f32 = hb.cast(bf, "float32")
    assert type(f32) is np.ndarray
    assert hb.cumsum(f32).tolist() == [0.0] * 8

    i64 = hb.cast(bf, "int64")
    assert type(i64) is np.ndarray
    assert hb.take(i64, hb.tensor([0, 1, 2], dtype=np.int64)).tolist() == [0, 0, 0]
    assert type(bf == 0) is np.ndarray


def test_hybrid_backend_jit_parity_bounds_and_readonly_preservation():
    from fluxway.common.tensor.backend import HybridBackend

    hb_jit = HybridBackend(default_device="cpu", enable_numba_jit=True)
    hb_nojit = HybridBackend(default_device="cpu", enable_numba_jit=False)

    # bincount JIT vs non-JIT dtype parity across weight dtypes
    idx = np.array([0, 2, 0, 1], dtype=np.int32)
    for w_dtype in ("float32", "int32", "int64", "uint32", "bfloat16", "float8_e4m3fn"):
        w = hb_jit.tensor([1, 2, 3, 4], dtype=w_dtype)
        r_jit = hb_jit.bincount(idx, weights=w, minlength=4)
        r_nojit = hb_nojit.bincount(idx, weights=w, minlength=4)
        assert r_jit.dtype == r_nojit.dtype
        np.testing.assert_array_equal(r_jit.view(np.uint8), r_nojit.view(np.uint8))

    # bincount validation errors
    with pytest.raises(ValueError):
        hb_jit.bincount(np.array([-1, 0], dtype=np.int32))
    with pytest.raises(ValueError):
        hb_jit.bincount(np.array([0, 1], dtype=np.int32), weights=np.array([1.0]))
    with pytest.raises(ValueError):
        hb_jit.bincount(np.array([[0, 1]], dtype=np.int32))
    with pytest.raises(ValueError):
        hb_jit.bincount(np.array([0, 1], dtype=np.int32), minlength=-1)

    # take bounds, negative indices, bool indices, 0-D
    x = hb_jit.tensor([10, 20, 30], dtype=np.int64)
    assert hb_jit.take(x, hb_jit.tensor([-1, 0], dtype=np.int64)).tolist() == [30, 10]
    assert hb_jit.take(x, np.array([True, False])).tolist() == [20, 10]
    with pytest.raises(IndexError):
        hb_jit.take(x, hb_jit.tensor([0, 3], dtype=np.int64))
    with pytest.raises(IndexError):
        hb_jit.take(x, hb_jit.tensor([-4], dtype=np.int64))

    # cumsum & argsort axis validation + 0-D
    with pytest.raises(np.exceptions.AxisError):
        hb_jit.cumsum(x, dim=1)
    with pytest.raises(np.exceptions.AxisError):
        hb_jit.argsort(x, dim=2, descending=True)
    scalar = np.array(5, dtype=np.int32)
    assert (
        hb_jit.argsort(scalar, dim=-1, descending=True).shape
        == np.argsort(scalar, axis=-1).shape
    )

    # mod mixed-width NumPy scalar parity
    big_u8 = np.arange(1 << 17, dtype=np.uint8)
    assert (
        hb_jit.mod(big_u8, np.int64(5)).dtype == hb_nojit.mod(big_u8, np.int64(5)).dtype
    )

    # tensor() must copy and never mutate caller's readonly array
    ro = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    ro.flags.writeable = False
    copied = hb_jit.tensor(ro)
    assert not ro.flags.writeable
    assert copied.flags.writeable
    copied[0] = 99.0
    assert ro[0] == 1.0


def test_torch_and_jax_backend_review_regressions():
    jax = pytest.importorskip("jax")
    torch = pytest.importorskip("torch")
    from fluxway.common.tensor.backend import HybridBackend, JaxBackend, TorchBackend

    tb = TorchBackend()
    ro = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    ro.flags.writeable = False
    t_ro = tb.tensor(ro)
    assert not ro.flags.writeable
    assert t_ro.tolist() == [1.0, 2.0, 3.0]
    rev = np.array([1.0, 2.0, 3.0], dtype=np.float32)[::-1]
    assert tb.tensor(rev).tolist() == [3.0, 2.0, 1.0]

    t_grad_f32 = torch.tensor([1.0, 2.0], dtype=torch.float32, requires_grad=True)
    assert torch_from_dlpack(t_grad_f32, torch).tolist() == [1.0, 2.0]
    t_fp8 = torch.zeros((2,), dtype=torch.float8_e4m3fn)
    hb = HybridBackend(default_device="cpu")
    assert (
        hb.from_dlpack(hb.to_dlpack(t_fp8)).dtype
        == DTypeRegistry.resolve("float8_e4m3fn").numpy_dtype
    )

    prev = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", False)
    try:
        jb = JaxBackend()
        a64 = jb.tensor([1, 2, 3], dtype=np.int64)
        assert jb.cumsum(a64).dtype == np.dtype(np.int64)
        assert jb.sum(a64).dtype == np.dtype(np.int64)
        assert jb.cat([a64, a64]).dtype == np.dtype(np.int64)
        assert jb.diff(a64).dtype == np.dtype(np.int64)
        assert jb.equal(a64, a64) is True
        assert jb.from_dlpack(t_grad_f32).dtype == np.dtype(np.float32)
        assert jb.asarray(t_grad_f32).dtype == np.dtype(np.float32)
    finally:
        jax.config.update("jax_enable_x64", prev)


def test_transport_tensor_complex64_scalar_and_schedule_policy_hashable():
    from fluxway.common.core.frozen_mapping import FrozenMap
    from fluxway.common.graph.policy import SchedulePolicy
    from fluxway.common.tensor.backend import use_backend
    from fluxway.common.tensor.transport_tensor import TransportTensor

    with use_backend("hybrid"):
        tt = TransportTensor.from_lists([[np.complex64(1.0 + 2.0j)]])
        assert tt.flat_values.dtype == np.dtype(np.complex64)
        assert complex(tt.flat_values[0, 0]) == complex(1.0 + 2.0j)

        rp = TransportTensor.from_row_partitioned(
            [[np.complex64(3.0 - 4.0j)]], width=1, global_shape=(1, 1)
        )
        assert rp.flat_values.dtype == np.dtype(np.complex64)
        assert complex(rp.flat_values[0]) == complex(3.0 - 4.0j)

    policy = SchedulePolicy.fifo()
    assert isinstance(policy.lane_priorities, FrozenMap)
    assert isinstance(policy.phase_priorities, FrozenMap)
    assert isinstance(hash(policy), int)
