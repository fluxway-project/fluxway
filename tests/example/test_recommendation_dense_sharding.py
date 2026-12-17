import numpy as np
import pytest


def test_dense_gradient_matches_parameter_sharding_before_accumulation(jax_cpu_pair):
    pytest.importorskip("flax")
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from fluxway.example.recommendation.dense_spmd import _place_gradient_like

    mesh = Mesh(np.asarray(jax_cpu_pair), ("dp",))
    reference = jax.device_put(
        np.zeros((1,), dtype=np.float32), NamedSharding(mesh, PartitionSpec())
    )
    local_gradient = jax.device_put(np.ones((1,), dtype=np.float32), jax_cpu_pair[0])

    placed = _place_gradient_like(local_gradient, reference)
    updated = reference + placed

    assert placed.sharding == reference.sharding
    assert placed.devices() == reference.devices() == set(jax_cpu_pair)
    np.testing.assert_array_equal(np.asarray(updated), np.ones((1,), dtype=np.float32))
