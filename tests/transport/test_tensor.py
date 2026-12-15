import pytest
import pickle
import jax.numpy as jnp
import numpy as np
from fluxway.common.coherence.allocation import AllocationRelation
from fluxway.common.coherence import (
    CoherenceStateTransitionError,
    TensorAccessIntent,
    UnsupportedAllocationHandoffError,
)
from fluxway.common.tensor.transport_tensor import (
    SymmetryReceipt,
    TransportTensor,
    runtime_allocation_relation,
)
from fluxway.common.tensor.backend import set_backend, get_backend
from fluxway.common.tensor.index_descriptor import ContinuousIndex


# Force JAX backend
@pytest.fixture(autouse=True)
def use_jax_backend():
    set_backend("jax")
    yield


@pytest.fixture(autouse=False)
def use_torch_backend():
    set_backend("torch")
    yield


def test_jax_zero_copy_construction():
    """
    Verify that constructing TransportTensor from a JAX array
    does not copy the data.
    """
    original_flat = jnp.arange(1000, dtype=jnp.float32)
    splits = [jnp.array([0, 500, 1000], dtype=jnp.int32)]

    tensor = TransportTensor(original_flat, splits)

    # Verify Identity
    assert tensor.flat_values is original_flat
    assert jnp.array_equal(tensor.flat_values, original_flat)


def test_single_symmetry_receipt_concatenate_returns_same_object():
    receipt = SymmetryReceipt(4, jnp.array([0, 1, 3], dtype=jnp.int32))

    result = SymmetryReceipt.concatenate([receipt], [3])

    assert result is receipt


def test_multiple_symmetry_receipts_concatenate_values():
    left = SymmetryReceipt(4, jnp.array([0, 1], dtype=jnp.int32))
    right = SymmetryReceipt(4, jnp.array([2, 3], dtype=jnp.int32))

    result = SymmetryReceipt.concatenate([left, right], [2, 2])

    assert result is not None
    assert jnp.array_equal(result.sender_rank_tags, jnp.array([0, 1, 2, 3]))


def test_symmetry_receipt_rejects_mixed_rank_domains_on_concatenate():
    left = SymmetryReceipt(2, jnp.array([0, 1], dtype=jnp.int32))
    right = SymmetryReceipt(3, jnp.array([2], dtype=jnp.int32))

    with pytest.raises(ValueError, match="rank domains"):
        SymmetryReceipt.concatenate([left, right], [2, 1])


def test_transport_tensor_rejects_receipt_length_mismatch():
    with pytest.raises(ValueError, match="receipt length"):
        TransportTensor(
            jnp.array([[1.0], [2.0]], dtype=jnp.float32),
            receipt=SymmetryReceipt(2, jnp.array([0], dtype=jnp.int32)),
        )


def test_flat_ragged_conversion():
    data = [[1.0, 2.0], [3.0, 4.0, 5.0]]
    tensor = TransportTensor.from_lists(data)

    backend = get_backend()
    # Use backend.tensor to allow conversion from lists if needed, but jap.array works too
    expected_flat = jnp.array([1.0, 2.0, 3.0, 4.0, 5.0])

    assert backend.equal(tensor.flat_values, expected_flat)
    assert len(tensor.nested_splits) == 1

    expected_splits = jnp.array([0, 2, 5], dtype=jnp.int32)
    assert backend.equal(tensor.nested_splits[0], expected_splits)

    assert tensor.to_lists() == data


def test_deep_nesting():
    data = [[[1.0], [2.0]], [[3.0]]]
    tensor = TransportTensor.from_lists(data)

    backend = get_backend()
    expected_flat = jnp.array([1.0, 2.0, 3.0])
    assert backend.equal(tensor.flat_values, expected_flat)

    assert len(tensor.nested_splits) == 2
    assert backend.equal(tensor.nested_splits[0], jnp.array([0, 2, 3], dtype=jnp.int32))
    assert backend.equal(
        tensor.nested_splits[1], jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    )

    assert tensor.to_lists() == data


def test_slicing_simple():
    data = [[1, 2], [3], [4, 5, 6]]
    tensor = TransportTensor.from_lists(data)
    backend = get_backend()

    sliced = tensor.slice(0, 2)

    assert sliced.to_lists() == [[1.0, 2.0], [3.0]]
    assert backend.equal(sliced.nested_splits[0], jnp.array([0, 2, 3], dtype=jnp.int32))


def test_slicing_empty():
    data = [[1, 2], [3, 4]]
    tensor = TransportTensor.from_lists(data)
    backend = get_backend()

    sliced = tensor.slice(0, 0)
    assert sliced.to_lists() == []

    # Check size using backend-agnostic way (or JAX property)
    # JAX arrays have .size property, Torch has .numel() or shape
    # backend.shape returns tuple
    shape = backend.shape(sliced.flat_values)
    assert shape[0] == 0


def test_serialization():
    data = [[1, 2], [3, 4]]
    tensor = TransportTensor.from_lists(data)
    backend = get_backend()

    serialized = pickle.dumps(tensor)
    deserialized = pickle.loads(serialized)

    assert deserialized.to_lists() == data
    assert backend.equal(deserialized.flat_values, tensor.flat_values)


def test_gather_reordering():
    # [[1, 2], [3], [4, 5, 6]]
    data = [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]]
    tensor = TransportTensor.from_lists(data)
    backend = get_backend()

    indices = backend.tensor([2, 0, 1], dtype=backend.int32())
    gathered = tensor.gather(indices)

    expected_list = [[4.0, 5.0, 6.0], [1.0, 2.0], [3.0]]
    assert gathered.to_lists() == expected_list

    expected_splits = backend.tensor([0, 3, 5, 6], dtype=backend.int32())
    assert backend.equal(gathered.nested_splits[0], expected_splits)


def test_dense_optimization():
    """
    Verify that dense input is optimized to use multidimensional flat_values
    and empty splits.
    """
    data = [[1.0, 2.0], [3.0, 4.0]]
    tensor = TransportTensor.from_lists(data)
    backend = get_backend()

    # 1. Check that splits are empty (meaning dense representation used)
    # The optimization we added converts uniform nested lists into a single dense tensor
    assert len(tensor.nested_splits) == 0

    # 2. Check flat_values shape is (2, 2)
    # Standard backend.shape returns a tuple/list
    shape = backend.shape(tensor.flat_values)
    assert tuple(shape) == (2, 2)

    # 3. Check operations still work
    # to_lists
    assert tensor.to_lists() == data

    # Slice
    sliced = tensor.slice(0, 1)
    # sliced flat_values should be (1, 2)
    sliced_shape = backend.shape(sliced.flat_values)
    assert tuple(sliced_shape) == (1, 2)
    assert sliced.to_lists() == [[1.0, 2.0]]

    # Gather
    indices = backend.tensor([1, 0], dtype=backend.int32())
    gathered = tensor.gather(indices)
    gathered_shape = backend.shape(gathered.flat_values)
    assert tuple(gathered_shape) == (2, 2)
    assert gathered.to_lists() == [[3.0, 4.0], [1.0, 2.0]]


def test_dense_optimization_3d():
    """
    Verify 3D dense optimization.
    """
    data = [[[1], [2]], [[3], [4]]]  # 2x2x1
    tensor = TransportTensor.from_lists(data)
    backend = get_backend()

    assert len(tensor.nested_splits) == 0

    shape = backend.shape(tensor.flat_values)
    assert tuple(shape) == (2, 2, 1)

    assert tensor.to_lists() == data


def test_ragged_bypass():
    """
    Ragged input should NOT be optimized and should retain splits.
    """
    data = [[1, 2], [3]]
    tensor = TransportTensor.from_lists(data)

    assert len(tensor.nested_splits) > 0  # Should have splits


def test_dense_init_optimization():
    """
    Verify initializing with a dense array directly (no splits provided) works efficiently.
    This simulates user pattern of passing a JAX array directly.
    """
    backend = get_backend()
    # Create (3, 2) dense array using backend
    dense_data = backend.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    # Init with just values, rely on default empty splits
    tensor = TransportTensor(dense_data)

    # 1. Check splits are empty
    assert len(tensor.nested_splits) == 0

    # 2. Check shape is preserved
    shape = backend.shape(tensor.flat_values)
    assert tuple(shape) == (3, 2)

    # 3. Check operations (slice/gather) work on this "dense wrapper"

    # Slice first 2
    sliced = tensor.slice(0, 2)
    assert backend.shape(sliced.flat_values) == (2, 2)
    assert len(sliced.nested_splits) == 0
    assert backend.equal(sliced.flat_values, dense_data[:2])

    # Gather [2, 0]
    indices = backend.tensor([2, 0], dtype=backend.int32())
    gathered = tensor.gather(indices)
    assert backend.shape(gathered.flat_values) == (2, 2)
    assert len(gathered.nested_splits) == 0

    expected_gathered = backend.tensor([[5.0, 6.0], [1.0, 2.0]])
    assert backend.equal(gathered.flat_values, expected_gathered)


def test_dense_init_bypass_splits():
    """
    Verify that even if splits are None, we treat it as dense.
    """
    backend = get_backend()
    dense_data = backend.tensor([1, 2, 3])
    tensor = TransportTensor(dense_data, nested_splits=[])
    assert len(tensor.nested_splits) == 0


def test_ragged_slice_offset():
    """Test slicing of a ragged tensor with non-zero start offset."""
    # Rows: [ [1, 2], [3], [4, 5, 6], [] ]
    # Splits: [0, 2, 3, 6, 6]
    splits = [jnp.array([0, 2, 3, 6, 6], dtype=jnp.int32)]
    values = jnp.array([1, 2, 3, 4, 5, 6], dtype=jnp.int32)

    tensor = TransportTensor(values, splits)

    # Slice [1:3] -> Rows [3], [4, 5, 6]
    # Corresponding splits in original: indices 1, 2.
    # Row 1: 3
    # Row 2: 4, 5, 6
    # New Splits should be: [0, 1, 4] (derived from local lengths 1, 3)

    sliced = tensor.slice(1, 3)

    assert sliced.is_ragged

    lists = sliced.to_lists()
    assert lists == [[3], [4, 5, 6]]

    # Check internals if possible (backend specific)
    backend = get_backend()
    assert backend.equal(sliced.nested_splits[0], jnp.array([0, 1, 4], dtype=jnp.int32))
    assert backend.equal(sliced.flat_values, jnp.array([3, 4, 5, 6], dtype=jnp.int32))


def test_ragged_slice_empty_result():
    """Test slicing resulting in empty tensor from ragged input."""
    splits = [jnp.array([0, 2, 3], dtype=jnp.int32)]
    values = jnp.array([1, 2, 3], dtype=jnp.int32)
    tensor = TransportTensor(values, splits)

    sliced = tensor.slice(0, 0)
    assert len(sliced.to_lists()) == 0
    assert sliced.flat_values.shape[0] == 0


def test_ragged_slice_out_of_bounds():
    """Test slicing with out of bounds indices."""
    splits = [jnp.array([0, 1], dtype=jnp.int32)]
    values = jnp.array([1], dtype=jnp.int32)
    tensor = TransportTensor(values, splits)

    sliced = tensor.slice(0, 10)  # Should behave like slice(0, 1)
    lists = sliced.to_lists()
    assert lists == [[1]]


def test_ragged_slice_multilevel():
    """Test slicing nested ragged tensor (3D equivalent)."""
    # Level 0 splits: defines rows.
    # Level 1 splits: defines sub-rows.
    # Example:
    # Row 0: [ [1, 2], [3] ]  (2 sub-rows)
    # Row 1: [ [4] ]          (1 sub-row)

    l0_splits = jnp.array([0, 2, 3], dtype=jnp.int32)
    l1_splits = jnp.array([0, 2, 3, 4], dtype=jnp.int32)
    values = jnp.array([1, 2, 3, 4], dtype=jnp.int32)

    tensor = TransportTensor(values, [l0_splits, l1_splits])

    # Slice [0:1] -> Should retention Row 0 only.
    sliced = tensor.slice(0, 1)

    lists = sliced.to_lists()
    assert lists == [[[1, 2], [3]]]

    # Slice [1:2] -> Retention Row 1
    sliced_2 = tensor.slice(1, 2)
    assert sliced_2.to_lists() == [[[4]]]


def test_ragged_dynamic_slice_interface():
    """Test usage of dynamic_slice on ragged tensor."""
    splits = [jnp.array([0, 2, 3, 6, 6], dtype=jnp.int32)]
    values = jnp.array([1, 2, 3, 4, 5, 6], dtype=jnp.int32)
    tensor = TransportTensor(values, splits)

    # Dynamic slice [1:3] (start=1, size=2)
    backend = get_backend()
    start = backend.tensor(1, dtype=backend.int32())
    size = backend.tensor(2, dtype=backend.int32())

    sliced = tensor.dynamic_slice(start, size)
    assert sliced.to_lists() == [[3], [4, 5, 6]]


# ============================================================
# ContinuousIndex tests
# ============================================================


def test_index_descriptor_chunk_materialize():
    """Chunk descriptor materializes to contiguous range."""
    from fluxway.common.tensor.transport_tensor import ContinuousIndex

    desc = ContinuousIndex.chunk(start=10, count=5)
    indices = desc.materialize()

    backend = get_backend()
    expected = backend.arange(10, 15, dtype=backend.int32())
    assert backend.equal(indices, expected)


def test_index_descriptor_cyclic_materialize():
    """Cyclic descriptor materializes to strided range."""
    from fluxway.common.tensor.transport_tensor import ContinuousIndex

    desc = ContinuousIndex.cyclic(start=1, step=4, count=3)
    indices = desc.materialize()

    backend = get_backend()
    expected = backend.tensor([1, 5, 9], dtype=backend.int32())
    assert backend.equal(indices, expected)


def test_index_descriptor_chunk_slice():
    """Chunk descriptor slice is O(1) — returns a new descriptor, not a tensor."""
    desc = ContinuousIndex.chunk(start=100, count=10)
    sub = desc.slice(2, 5)  # indices [102, 103, 104]

    assert isinstance(sub, ContinuousIndex)
    assert sub.pattern.name == "CONTIGUOUS"
    assert sub.start == 102
    assert sub.count == 3

    backend = get_backend()
    expected = backend.tensor([102, 103, 104], dtype=backend.int32())
    assert backend.equal(sub.materialize(), expected)


def test_index_descriptor_cyclic_slice():
    """Cyclic descriptor slice is O(1)."""
    desc = ContinuousIndex.cyclic(start=0, step=4, count=8)
    # Original: [0, 4, 8, 12, 16, 20, 24, 28]
    sub = desc.slice(2, 5)  # elements at positions 2,3,4 → [8, 12, 16]

    assert isinstance(sub, ContinuousIndex)
    assert sub.pattern.name == "STRIDED"
    assert sub.start == 8
    assert sub.step == 4
    assert sub.count == 3

    backend = get_backend()
    expected = backend.tensor([8, 12, 16], dtype=backend.int32())
    assert backend.equal(sub.materialize(), expected)


# ============================================================
# Index propagation tests
# ============================================================


def test_slice_propagates_explicit_routing_indices():
    """Slicing a tensor with explicit routing_indices propagates sub-indices."""
    backend = get_backend()
    data = backend.tensor([10.0, 20.0, 30.0, 40.0, 50.0])
    indices = backend.tensor([100, 101, 102, 103, 104], dtype=backend.int32())

    tensor = TransportTensor(data, routing_indices=indices)
    sliced = tensor.slice(1, 4)

    assert sliced.routing_indices == backend.tensor(
        [101, 102, 103], dtype=backend.int32()
    )
    assert backend.equal(sliced.flat_values, backend.tensor([20.0, 30.0, 40.0]))


def test_slice_propagates_descriptor():
    """Slicing a tensor with ContinuousIndex derives O(1) sub-descriptor."""
    from fluxway.common.tensor.transport_tensor import ContinuousIndex

    backend = get_backend()
    data = backend.tensor([10.0, 20.0, 30.0, 40.0, 50.0])
    desc = ContinuousIndex.chunk(start=50, count=5)

    tensor = TransportTensor(data, routing_indices=desc)
    sliced = tensor.slice(1, 4)

    assert isinstance(sliced.routing_indices, ContinuousIndex)
    assert sliced.routing_indices.start == 51
    assert sliced.routing_indices.count == 3

    expected = backend.tensor([51, 52, 53], dtype=backend.int32())
    assert sliced.routing_indices == expected


def test_dynamic_slice_propagates_descriptor():
    """dynamic_slice with tensor args also propagates descriptor."""
    from fluxway.common.tensor.transport_tensor import ContinuousIndex

    backend = get_backend()
    data = backend.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    desc = ContinuousIndex.chunk(start=0, count=6)

    tensor = TransportTensor(data, routing_indices=desc)
    start = backend.tensor(2, dtype=backend.int32())
    size = backend.tensor(3, dtype=backend.int32())
    sliced = tensor.dynamic_slice(start, size)

    assert isinstance(sliced.routing_indices, ContinuousIndex)
    assert sliced.routing_indices.start == 2
    assert sliced.routing_indices.count == 3


def test_gather_propagates_routing_indices():
    """Gather reorders routing_indices correctly, destroys descriptor."""
    from fluxway.common.tensor.transport_tensor import ContinuousIndex

    backend = get_backend()
    data = backend.tensor([10.0, 20.0, 30.0, 40.0])
    desc = ContinuousIndex.chunk(start=100, count=4)

    tensor = TransportTensor(data, routing_indices=desc)
    perm = backend.tensor([3, 1, 0, 2], dtype=backend.int32())
    gathered = tensor.gather(perm)

    assert not isinstance(gathered.routing_indices, ContinuousIndex)
    expected = backend.tensor([103, 101, 100, 102], dtype=backend.int32())
    assert gathered.routing_indices == expected


def test_gather_propagates_explicit_indices():
    """Gather with explicit routing_indices reorders correctly."""
    backend = get_backend()
    data = backend.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    indices = backend.tensor([10, 20, 30], dtype=backend.int32())

    tensor = TransportTensor(data, routing_indices=indices)
    perm = backend.tensor([2, 0], dtype=backend.int32())
    gathered = tensor.gather(perm)

    expected_indices = backend.tensor([30, 10], dtype=backend.int32())
    assert gathered.routing_indices == expected_indices
    assert backend.equal(gathered.flat_values, backend.tensor([[5.0, 6.0], [1.0, 2.0]]))


def test_no_indices_stays_none():
    """Operations on tensor without indices retention routing_indices as None."""
    backend = get_backend()
    data = backend.tensor([1.0, 2.0, 3.0])
    tensor = TransportTensor(data)

    sliced = tensor.slice(0, 2)
    assert sliced.routing_indices is None

    gathered = tensor.gather(backend.tensor([1, 0], dtype=backend.int32()))
    assert gathered.routing_indices is None


def test_descriptor_serialization():
    """ContinuousIndex survives pickle round-trip."""
    backend = get_backend()
    data = backend.tensor([1.0, 2.0, 3.0])
    desc = ContinuousIndex.chunk(start=42, count=3)

    tensor = TransportTensor(data, routing_indices=desc)

    serialized = pickle.dumps(tensor)
    restored = pickle.loads(serialized)

    assert isinstance(restored.routing_indices, ContinuousIndex)
    assert restored.routing_indices.start == 42
    assert restored.routing_indices.count == 3

    expected = backend.tensor([42, 43, 44], dtype=backend.int32())
    assert restored.routing_indices == expected


def test_slice_then_gather_chain():
    """Chain: slice (preserves descriptor) → gather (materializes)."""
    from fluxway.common.tensor.transport_tensor import ContinuousIndex

    backend = get_backend()
    data = backend.tensor([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    desc = ContinuousIndex.chunk(start=0, count=6)

    tensor = TransportTensor(data, routing_indices=desc)

    # slice [1:5] → routing_indices is still ContinuousIndex (start=1, count=4)
    sliced = tensor.slice(1, 5)
    assert isinstance(sliced.routing_indices, ContinuousIndex)
    assert sliced.routing_indices.start == 1
    assert sliced.routing_indices.count == 4

    perm = backend.tensor([2, 0], dtype=backend.int32())
    gathered = sliced.gather(perm)

    assert not isinstance(gathered.routing_indices, ContinuousIndex)
    expected = backend.tensor([3, 1], dtype=backend.int32())
    assert gathered.routing_indices == expected


def test_from_tensor_and_slice():
    """Verify TransportTensor.from_tensor with slice objects."""
    backend = get_backend()
    data = backend.tensor([10.0, 20.0, 30.0, 40.0])

    tensor = TransportTensor.from_tensor(data, routing_indices=slice(100, 104))

    assert isinstance(tensor.routing_indices, ContinuousIndex)
    assert tensor.routing_indices.start == 100
    assert tensor.routing_indices.count == 4

    expected = backend.tensor([100, 101, 102, 103], dtype=backend.int32())
    assert tensor.routing_indices == expected

    tensor_strided = TransportTensor.from_tensor(
        data, routing_indices=slice(10, None, 2)
    )
    assert isinstance(tensor_strided.routing_indices, ContinuousIndex)
    assert tensor_strided.routing_indices.start == 10
    assert tensor_strided.routing_indices.count == 4


def test_runtime_readonly_and_invalidation_fail_fast():
    set_backend("numba_cpu")
    tensor = TransportTensor(np.arange(4, dtype=np.int64))

    tensor._set_runtime_access_intent(TensorAccessIntent.READONLY)
    values = tensor.flat_values

    assert not values.flags.writeable
    with pytest.raises(ValueError):
        values[0] = 9

    tensor._invalidate_runtime_access()
    with pytest.raises(CoherenceStateTransitionError, match="invalidated"):
        _ = tensor.flat_values


def test_runtime_allocation_relation_is_exact_overlap_or_disjoint():
    set_backend("numba_cpu")
    values = np.arange(8, dtype=np.int64)

    assert (
        runtime_allocation_relation(values, values.reshape(2, 4))
        is AllocationRelation.EXACT
    )
    assert runtime_allocation_relation(values, values[2:]) is AllocationRelation.OVERLAP
    assert (
        runtime_allocation_relation(values, values.copy())
        is AllocationRelation.DISJOINT
    )
    with pytest.raises(UnsupportedAllocationHandoffError):
        runtime_allocation_relation(object(), object())


def test_zero_copy_alias_has_independent_runtime_lifetime():
    import numpy as np
    from fluxway.common.tensor.transport_tensor import TransportTensor

    values = np.arange(6, dtype=np.float32)
    tensor = TransportTensor(values)
    alias = tensor.zero_copy_alias()

    assert alias is not tensor
    assert (
        alias.flat_values.__array_interface__["data"][0]
        == values.__array_interface__["data"][0]
    )
    tensor._invalidate_runtime_access()
    assert alias.flat_values.tolist() == values.tolist()


def test_zero_copy_alias_has_independent_coherence_ticket_lifetime():
    values = np.arange(6, dtype=np.float32)
    tensor = TransportTensor(values)
    tensor._bind_coherence_ticket_id(7)

    for make_alias in (tensor.zero_copy_alias, tensor.zero_copy_readonly_alias):
        alias = make_alias()

        assert tensor.coherence_ticket_id == 7
        assert alias.coherence_ticket_id is None

        alias._bind_coherence_ticket_id(11)
        assert alias.coherence_ticket_id == 11
        assert tensor.coherence_ticket_id == 7


def test_zero_copy_readonly_alias_is_readonly_until_operator_grant():
    import numpy as np
    from fluxway.common.coherence import TensorAccessIntent
    from fluxway.common.tensor.transport_tensor import TransportTensor

    values = np.arange(6, dtype=np.float32)
    tensor = TransportTensor(values)
    alias = tensor.zero_copy_readonly_alias()

    assert alias is not tensor
    assert (
        alias.flat_values.__array_interface__["data"][0]
        == values.__array_interface__["data"][0]
    )
    assert alias._runtime_access_intent is TensorAccessIntent.READONLY
    with pytest.raises(ValueError):
        alias.flat_values[0] = 99

    alias._set_runtime_access_intent(TensorAccessIntent.WRITABLE)
    alias.flat_values[0] = 99
    assert values[0] == 99


@pytest.mark.parametrize(
    "dtype_name,rows",
    [
        ("uint8", [[0, 255], [7], [1, 2, 3]]),
        ("int8", [[-128, 127], [0], [-1, 2, 3]]),
        ("uint16", [[0, 65535], [10], [1, 2, 3]]),
        ("int16", [[-32768, 32767], [0], [-5, 5, 1]]),
        ("complex64", [[1.0 + 2.0j, -3.0j], [4.0 + 0.0j], [0.5 - 0.5j]]),
        ("complex128", [[1.0 + 2.0j, -3.0j], [4.0 + 0.0j], [0.5 - 0.5j]]),
        ("bfloat16", [[1.0, 2.0], [4.0], [0.5, 1.5]]),
        ("float8_e4m3fn", [[1.0, 2.0], [4.0], [0.5, 1.5]]),
    ],
)
def test_transport_tensor_extended_dtypes_ragged_slice_and_gather(dtype_name, rows):
    from fluxway.common.tensor.dtype import DTypeRegistry

    spec = DTypeRegistry.resolve(dtype_name)
    tt = TransportTensor.from_lists(rows, dtype=dtype_name)
    backend = get_backend()

    assert np.dtype(backend.dtype(tt.flat_values)) == spec.numpy_dtype
    sliced = tt.slice(0, 2)
    assert np.dtype(backend.dtype(sliced.flat_values)) == spec.numpy_dtype
    assert len(sliced.to_lists()) == 2

    gathered = tt.gather(backend.tensor([2, 0], dtype=backend.int32()))
    assert np.dtype(backend.dtype(gathered.flat_values)) == spec.numpy_dtype
    assert len(gathered.to_lists()) == 2


def test_transport_tensor_from_lists_infers_complex_when_dtype_none():
    tt_dense = TransportTensor.from_lists([[1.0 + 2.0j, 3.0 - 4.0j]])
    tt_ragged = TransportTensor.from_lists([[1.0 + 2.0j], [3.0j, -1.0 + 0.0j]])
    backend = get_backend()
    assert np.dtype(backend.dtype(tt_dense.flat_values)) == np.dtype(np.complex64)
    assert np.dtype(backend.dtype(tt_ragged.flat_values)) == np.dtype(np.complex64)

    # Real lists without explicit dtype retain float32 default contract.
    tt_real = TransportTensor.from_lists([[1, 2], [3]])
    assert np.dtype(backend.dtype(tt_real.flat_values)) == np.dtype(np.float32)
