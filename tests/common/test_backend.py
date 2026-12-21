import pytest
import numpy as np
from fluxway.common.tensor.backend import (
    JaxBackend,
    TensorBackendRegistration,
    TensorBackendRegistry,
    as_native_zerocopy,
    get_backend,
    prepare_dlpack_input,
    use_backend,
)
from fluxway.common.tensor.transport_tensor import TransportTensor
from fluxway.common.coherence import CoherenceStateTransitionError


def test_prepare_dlpack_input_isolates_readonly_storage():
    source = np.arange(8, dtype=np.int64)
    source.flags.writeable = False

    prepared = prepare_dlpack_input(source)

    assert prepared.flags.writeable
    assert not np.shares_memory(prepared, source)
    assert not source.flags.writeable
    np.testing.assert_array_equal(prepared, source)


def test_jax_cpu_selection_respects_explicit_device_scope(jax_cpu_pair):
    import jax

    backend = JaxBackend()
    second = jax_cpu_pair[1]
    with jax.default_device(second):
        assert backend.zeros((1,), device="cpu").devices() == {second}
    with pytest.raises(ValueError, match="exactly one device"):
        backend.zeros((1,), device="cpu")


def test_jax_dlpack_import_preserves_uint64_with_local_scope():
    pytest.importorskip("jax")
    source = np.array([2**40], dtype=np.uint64)

    adopted = JaxBackend().asarray(source, copy=None)

    assert adopted.dtype == np.uint64
    assert int(adopted[0]) == 2**40


def test_jax_readonly_coherence_alias_imports_without_copy(tmp_path):
    pytest.importorskip("jax")
    source = np.memmap(
        tmp_path / "source.bin", mode="w+", dtype=np.float32, shape=(32,)
    )
    source[:] = np.arange(source.size, dtype=source.dtype)
    tensor = TransportTensor(source).zero_copy_readonly_alias()

    result = JaxBackend().asarray(tensor, copy=False)

    np.testing.assert_array_equal(np.asarray(result), source)
    assert result.unsafe_buffer_pointer() == source.ctypes.data
    assert not tensor.flat_values.flags.writeable
    exported = tensor.dlpack_values_for_consumer()
    assert exported.flags.writeable
    assert (
        exported.__array_interface__["data"][0] == source.__array_interface__["data"][0]
    )


def test_jax_readonly_foreign_array_requires_explicit_copy_policy():
    pytest.importorskip("jax")
    source = np.arange(32, dtype=np.float32)
    source.flags.writeable = False

    with pytest.raises(BufferError, match="Cannot export readonly array"):
        JaxBackend().asarray(source, copy=False)

    result = JaxBackend().asarray(source, copy=None)
    np.testing.assert_array_equal(np.asarray(result), source)


def test_jax_copy_true_creates_distinct_allocation():
    pytest.importorskip("jax")
    source = np.arange(1024, dtype=np.float32)

    result = JaxBackend().asarray(source, copy=True)

    np.testing.assert_array_equal(np.asarray(result), source)
    source[0] = -1
    assert float(result[0]) == 0.0


def test_jax_unknown_readonly_transport_requires_copy_for_zero_copy_policy():
    pytest.importorskip("jax")
    source = np.arange(32, dtype=np.float32)
    source.flags.writeable = False
    tensor = TransportTensor(source).zero_copy_readonly_alias()

    with pytest.raises(CoherenceStateTransitionError, match="physically writable"):
        JaxBackend().asarray(tensor, copy=False)

    result = JaxBackend().asarray(tensor, copy=None)
    np.testing.assert_array_equal(np.asarray(result), source)


def test_jax_readonly_jax_payload_keeps_native_zero_copy_identity():
    jnp = pytest.importorskip("jax.numpy")

    source = jnp.arange(32, dtype=jnp.float32)
    tensor = TransportTensor(source).zero_copy_readonly_alias()

    result = JaxBackend().asarray(tensor, copy=False)

    assert result is source


def test_jax_dlpack_export_rejects_invalidated_and_released_tensor():
    pytest.importorskip("jax")
    invalidated = TransportTensor(
        np.arange(8, dtype=np.float32)
    ).zero_copy_readonly_alias()
    invalidated._invalidate_runtime_access()
    with pytest.raises(CoherenceStateTransitionError, match="invalidated"):
        JaxBackend().asarray(invalidated, copy=False)

    released = TransportTensor(
        np.arange(8, dtype=np.float32)
    ).zero_copy_readonly_alias()
    released._invalidate_runtime_access()
    released._release_runtime_payload()
    with pytest.raises(CoherenceStateTransitionError, match="released"):
        JaxBackend().asarray(released, copy=None)


def test_jax_asarray_propagates_broken_dlpack_error():
    pytest.importorskip("jax")

    class BrokenDLPackTensor:
        dtype = np.dtype(np.float32)
        shape = (1,)

        def __dlpack__(self, stream=None):
            raise RuntimeError("broken DLPack exporter")

        def __dlpack_device__(self):
            return (1, 0)

    with pytest.raises(RuntimeError, match="broken DLPack exporter"):
        JaxBackend().asarray(BrokenDLPackTensor(), copy=False)


def test_jax_dlpack_slice_multidim():
    try:
        with use_backend("jax"):
            pass
    except ImportError:
        pytest.skip("JAX not available")

    from fluxway.common.tensor.backend import JaxViewWrapper

    with use_backend("jax"):
        backend = get_backend()
        arr = backend.arange(0, 16, dtype=backend.int32()).reshape((4, 4))

        # Test 1: Simple Slice [1:3, 1:3] -> [[5, 6], [9, 10]]
        cursor = (slice(1, 3), slice(1, 3))
        dlpack = backend.get_dlpack_slice(arr, cursor)

        if hasattr(dlpack, "__cuda_array_interface__"):
            import jax.numpy as jnp

            view_jnp = None
            try:
                view_jnp = jnp.asarray(dlpack)
            except Exception as e:
                pytest.skip(f"JAX failed to consume __cuda_array_interface__: {e}")

            np.testing.assert_array_equal(
                backend.to_numpy(view_jnp), backend.to_numpy(arr[1:3, 1:3])
            )
        elif isinstance(dlpack, JaxViewWrapper):
            assert dlpack.arr is arr
            assert dlpack.slices == cursor
            # Zero-copy verification via __array_interface__
            view_np = np.asarray(dlpack)
            np.testing.assert_array_equal(view_np, backend.to_numpy(arr[1:3, 1:3]))
        else:
            raise AssertionError(
                f"Unexpected dlpack type {type(dlpack)} for cursor {cursor}"
            )

        # Test 2: Strided Slice [::2, ::2]
        cursor = (slice(None, None, 2), slice(None, None, 2))
        dlpack = backend.get_dlpack_slice(arr, cursor)

        if hasattr(dlpack, "__cuda_array_interface__"):
            import jax.numpy as jnp

            view_jnp = None
            try:
                view_jnp = jnp.asarray(dlpack)
            except Exception as e:
                pytest.skip(f"JAX failed to consume __cuda_array_interface__: {e}")
            np.testing.assert_array_equal(
                backend.to_numpy(view_jnp), backend.to_numpy(arr[::2, ::2])
            )
        elif isinstance(dlpack, JaxViewWrapper):
            view_np = np.asarray(dlpack)
            np.testing.assert_array_equal(view_np, backend.to_numpy(arr[::2, ::2]))

        # Test 3: Mixed Access [1, :]
        cursor = (1, slice(None))
        dlpack = backend.get_dlpack_slice(arr, cursor)

        if hasattr(dlpack, "__cuda_array_interface__"):
            import jax.numpy as jnp

            view_jnp = None
            try:
                view_jnp = jnp.asarray(dlpack)
            except Exception as e:
                pytest.skip(f"JAX failed to consume __cuda_array_interface__: {e}")
            np.testing.assert_array_equal(
                backend.to_numpy(view_jnp), backend.to_numpy(arr[1, :])
            )
        elif isinstance(dlpack, JaxViewWrapper):
            view_np = np.asarray(dlpack)
            np.testing.assert_array_equal(view_np, backend.to_numpy(arr[1, :]))


def test_torch_dlpack_slice_multidim():
    try:
        with use_backend("torch"):
            pass
    except ImportError:
        pytest.skip("PyTorch not available")

    with use_backend("torch"):
        backend = get_backend()
        from torch.utils.dlpack import from_dlpack

        arr = backend.arange(0, 16, dtype=backend.int32()).reshape((4, 4))

        # Test 1: Simple Slice
        cursor = (slice(1, 3), slice(1, 3))
        dlpack = backend.get_dlpack_slice(arr, cursor)
        view = from_dlpack(dlpack)
        expected = arr[1:3, 1:3]
        assert backend.equal(view, expected)

        # Test 2: Mixed Access [1, :]
        cursor = (1, slice(None))
        dlpack = backend.get_dlpack_slice(arr, cursor)
        view = from_dlpack(dlpack)
        expected = arr[1, :]
        assert backend.equal(view, expected)


# ===========================================================================
# get_contiguous_view — unified 1-D slice abstraction
# ===========================================================================


def test_contiguous_view_default_backend():
    """Default (numpy-backed) backend falls back to a plain Python slice."""
    backend = get_backend()
    arr = np.arange(100, dtype=np.float32)
    for offset, count in [(0, 10), (5, 20), (50, 50), (99, 1), (0, 100)]:
        view = backend.get_contiguous_view(arr, offset, count)
        np.testing.assert_array_equal(view, arr[offset : offset + count])


def test_contiguous_view_jax_returns_wrapper():
    """JaxBackend.get_contiguous_view returns a JaxViewWrapper with the
    original array reference and the correct slice (zero-copy guarantee)."""
    try:
        from fluxway.common.tensor.backend import JaxBackend, JaxViewWrapper
        import jax.numpy as jnp
    except ImportError:
        pytest.skip("JAX not available")
        return  # unreachable, but informs pyrefly that imports are always bound

    b = JaxBackend()
    assert b.supports_zero_copy_view is True

    arr = jnp.arange(100, dtype=jnp.float32)
    for offset, count in [(0, 10), (5, 20), (50, 50), (99, 1)]:
        view = b.get_contiguous_view(arr, offset, count)
        assert isinstance(view, JaxViewWrapper), (
            f"Expected JaxViewWrapper, got {type(view)}"
        )
        assert view.arr is arr, "JaxViewWrapper must reference the original array"
        assert view.slices == slice(offset, offset + count)


def test_contiguous_view_jax_wrapper_array_interface():
    """JaxViewWrapper.__array_interface__ exposes the correct shape and dtype."""
    try:
        from fluxway.common.tensor.backend import JaxViewWrapper
    except ImportError:
        pytest.skip("JAX not available")
        return  # unreachable, but informs pyrefly that imports are always bound

    arr = np.arange(100, dtype=np.float32)
    wrapper = JaxViewWrapper(arr, slice(5, 25))
    iface = wrapper.__array_interface__
    assert iface["shape"] == (20,), iface["shape"]
    assert iface["typestr"] == arr.dtype.str


def test_as_native_zerocopy_numba_cuda():
    cuda = pytest.importorskip("numba.cuda")
    cp = pytest.importorskip("cupy")
    if not cuda.is_available():
        pytest.skip("CUDA not available for Numba")
        return

    nb_arr = cuda.to_device(np.arange(16, dtype=np.float32))
    assert nb_arr is not None
    native = as_native_zerocopy(nb_arr)

    assert isinstance(native, cp.ndarray)
    assert nb_arr.device_ctypes_pointer.value == native.data.ptr
    np.testing.assert_array_equal(cp.asnumpy(native), np.arange(16))


def test_jax_asarray_transport_tensor_and_numba_zero_copy():
    from fluxway.common.tensor.transport_tensor import TransportTensor

    jax = pytest.importorskip("jax")
    cp = pytest.importorskip("cupy")
    cuda = pytest.importorskip("numba.cuda")
    if not cuda.is_available():
        pytest.skip("CUDA not available")
        return

    try:
        jax_gpu_devices = jax.devices("gpu")
    except RuntimeError as error:
        if "no platforms that are instances of gpu are present" not in str(error):
            raise
        pytest.skip("JAX GPU backend not available")
        return
    if not jax_gpu_devices:
        pytest.skip("JAX GPU backend has no devices")
        return

    with use_backend("jax"):
        b = get_backend()

        # CuPy TransportTensor unwrapping
        cp_arr = cp.arange(16, dtype=cp.float32)
        tt_cp = TransportTensor(flat_values=cp_arr)
        jax_cp = b.asarray(tt_cp, copy=False)
        assert isinstance(jax_cp, jax.Array)
        assert jax_cp.unsafe_buffer_pointer() == cp_arr.data.ptr

        # Numba TransportTensor unwrapping
        nb_arr = cuda.to_device(np.arange(16, dtype=np.float32))
        assert nb_arr is not None
        tt_nb = TransportTensor(flat_values=nb_arr)
        jax_nb = b.asarray(tt_nb, copy=False)
        assert isinstance(jax_nb, jax.Array)
        assert jax_nb.unsafe_buffer_pointer() == nb_arr.device_ctypes_pointer.value

        # Non-contiguous GPU array
        sliced_cp = cp_arr[::2]
        jax_sliced = b.asarray(sliced_cp, copy=None)
        assert isinstance(jax_sliced, jax.Array)
        np.testing.assert_array_equal(
            np.asarray(jax.device_get(jax_sliced)), np.arange(16)[::2]
        )


def test_jax_backend_x64_preservation_wrapper_slicing_and_argsort():
    import pickle

    jax = pytest.importorskip("jax")
    from fluxway.common.tensor.backend import JaxViewWrapper, JaxBackend

    backend = JaxBackend()

    # Verify x64 is preserved even when global jax_enable_x64 is False.
    prev_x64 = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", False)
    try:
        for dt in (np.int64, np.uint64, np.float64, np.complex128):
            arr = backend.tensor([1, 2, 3], dtype=dt)
            assert arr.dtype == np.dtype(dt)
            copied = backend.asarray(arr, copy=True)
            assert copied.dtype == np.dtype(dt)

            empty = backend.zeros((0, 2), dtype=dt)
            gathered = backend.gather(empty, 0, backend.zeros((2, 2), dtype=np.int32))
            taken = backend.take(empty, backend.zeros((2,), dtype=np.int32))
            selected = backend.select(empty, 0, 0)
            assert gathered.dtype == np.dtype(dt)
            assert taken.dtype == np.dtype(dt)
            assert selected.dtype == np.dtype(dt)

            wrapper = JaxViewWrapper(arr, slice(0, 2))
            restored = pickle.loads(pickle.dumps(wrapper))
            assert restored.dtype == np.dtype(dt)
    finally:
        jax.config.update("jax_enable_x64", prev_x64)

    # JaxViewWrapper slicing works for bfloat16, uint8, complex64, float8_e4m3fn.
    for dt_name in ("uint8", "int8", "bfloat16", "complex64", "float8_e4m3fn"):
        arr = backend.tensor([1, 2, 3, 4], dtype=dt_name)
        wrapper = JaxViewWrapper(arr, slice(1, 3))
        iface = wrapper.__array_interface__
        assert iface["shape"] == (2,)
        assert wrapper.dtype == arr.dtype
        np.testing.assert_array_equal(
            np.asarray(wrapper).view(np.uint8),
            np.asarray(arr[1:3]).view(np.uint8),
        )

    # argsort descending works for bool and uint8 without negating unsigned/bool.
    u8 = backend.tensor([0, 255, 1, 255, 0], dtype=np.uint8)
    assert backend.argsort(u8, dim=0, descending=True, stable=True).tolist() == [
        1,
        3,
        2,
        0,
        4,
    ]
    b_arr = backend.tensor([False, True, False, True], dtype=np.bool_)
    assert backend.argsort(b_arr, dim=0, descending=True, stable=True).tolist() == [
        1,
        3,
        0,
        2,
    ]


def test_torch_backend_extended_dtypes_unique_readonly_and_mean():
    torch = pytest.importorskip("torch")
    from fluxway.common.tensor.backend import TorchBackend

    backend = TorchBackend()
    for dtype_name in (
        "uint8",
        "int8",
        "uint16",
        "int16",
        "uint32",
        "uint64",
        "bool",
        "complex64",
        "complex128",
        "bfloat16",
        "float8_e4m3fn",
        "float8_e5m2",
    ):
        tdt = backend.resolve_dtype(dtype_name)
        assert isinstance(tdt, torch.dtype)

        if dtype_name == "bool":
            raw = np.array([True, False, True], dtype=np.bool_)
        elif dtype_name.startswith("complex"):
            raw = np.array([1.0 + 2.0j, -3.0 + 0.5j, 0.0 - 1.0j], dtype=dtype_name)
        else:
            raw = np.array([1, 2, 3], dtype=dtype_name)

        t = backend.as_tensor(raw, dtype=dtype_name)
        assert t.dtype == tdt
        np_back = backend.to_numpy(t)
        assert np_back.dtype == raw.dtype
        np.testing.assert_array_equal(np_back.view(np.uint8), raw.view(np.uint8))

        cap = backend.to_dlpack(t)
        reimported = backend.from_dlpack(cap)
        assert reimported.dtype == tdt
        np.testing.assert_array_equal(
            backend.to_numpy(reimported).view(np.uint8), raw.view(np.uint8)
        )

    # unique with return_index=True matches NumPy semantics including empty tensors.
    x = backend.tensor([30, 10, 20, 10, 30], dtype="int64")
    u, idx, inv, counts = backend.unique(
        x, return_index=True, return_inverse=True, return_counts=True
    )
    assert u.tolist() == [10, 20, 30]
    assert idx.tolist() == [1, 2, 0]
    assert inv.tolist() == [2, 0, 1, 0, 2]
    assert counts.tolist() == [2, 1, 2]

    empty_u, empty_idx = backend.unique(
        backend.zeros((0,), dtype="int64"), return_index=True
    )
    assert empty_u.numel() == 0 and empty_idx.numel() == 0

    # readonly_view accepts torch.Tensor and mean works on integer/bool tensors.
    assert backend.readonly_view(x) is x
    assert (
        backend.item(backend.mean(backend.tensor([1, 2, 3, 4], dtype="uint8"))) == 2.5
    )
    assert (
        backend.item(
            backend.mean(backend.tensor([True, False, True, True], dtype="bool"))
        )
        == 0.75
    )


def test_backend_asarray_tree():
    jax = pytest.importorskip("jax")
    with use_backend("jax"):
        b = get_backend()
        tree = {
            "a": np.arange(5),
            "b": [np.arange(3), np.arange(4)],
            "c": (np.arange(2),),
        }
        res = b.asarray_tree(tree, copy=None)

        assert isinstance(res["a"], jax.Array)
        assert isinstance(res["b"][0], jax.Array)
        assert isinstance(res["b"][1], jax.Array)
        assert isinstance(res["c"][0], jax.Array)


def test_backend_registration_owns_all_names_atomically():
    class Registry(TensorBackendRegistry):
        _REGISTRATIONS = {}

    def plugin(name, *aliases):
        return TensorBackendRegistration(name, name, JaxBackend, JaxBackend, aliases)

    Registry.register(plugin("foo", "bar"))
    Registry.register(plugin("foo_fast", "legacy"))
    assert Registry.normalize_family("foo_fast_cpu") == "foo_fast"
    for conflict in (
        plugin("bar"),
        plugin("foo_fast", "BAR"),
        plugin("foo_fast", "foo"),
    ):
        with pytest.raises(ValueError, match="already registered"):
            Registry.register(conflict, overwrite=True)
    assert Registry.normalize_name("legacy") == "foo_fast"
    assert Registry.normalize_name("bar") == "foo"
    Registry.register(plugin("foo_fast", "new"), overwrite=True)
    assert Registry.normalize_name("NEW") == "foo_fast"
    with pytest.raises(ValueError, match="Unknown"):
        Registry.normalize_name("legacy")
    Registry.unregister("foo_fast")
    for name in ("new", "legacy", "foo_fast"):
        with pytest.raises(ValueError, match="Unknown"):
            Registry.create(name)
    assert Registry.supported_worker_backends() == ("foo",)
