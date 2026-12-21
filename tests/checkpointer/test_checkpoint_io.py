import numpy as np
import pytest

from fluxway.common.types.checkpoint import (
    CheckpointRuntimeContext,
    CheckpointRuntimeRole,
    CheckpointCommitPermit,
    SaveSession,
    CommitSaveSession,
    RestoreSession,
    CheckpointCut,
    TopologySnapshot,
)
from fluxway.control_plane.checkpointer.safetensors_component import (
    SafeTensorsCheckpointComponent,
    _flatten_worker_state,
    _unflatten_worker_state,
    load_worker_state,
    save_worker_state,
)


def test_safetensors_format_round_trips_nested_tensor_state(tmp_path):
    pytest.importorskip("safetensors")
    state = {
        "weights": np.array([1.0, 2.0], dtype=np.float32),
        "config": {"step": 3, "enabled": True},
    }
    tensors = tmp_path / "state.safetensors"
    metadata = tmp_path / "state.meta.json"

    save_worker_state(state, str(tensors), str(metadata))
    restored = load_worker_state(str(tensors), str(metadata))

    np.testing.assert_array_equal(restored["weights"], state["weights"])
    assert restored["config"] == state["config"]


def test_safetensors_flatten_round_trips_small_pure_state():
    state = {"value": np.array([3]), "nested": {"step": 7}}
    tensors, metadata = _flatten_worker_state(state)
    restored = _unflatten_worker_state(tensors, metadata)
    np.testing.assert_array_equal(restored["value"], state["value"])
    assert restored["nested"] == {"step": 7}


@pytest.mark.asyncio
async def test_safetensors_component_uses_transaction_context(tmp_path):
    pytest.importorskip("safetensors")
    restored: list[dict[str, object]] = []

    async def save(module, context):
        assert context.cut.position == 5
        return {"value": np.array([5], dtype=np.int64)}

    async def restore(module, state, context):
        restored.append(state)

    topology = TopologySnapshot(1, (), ())
    save_session = SaveSession(
        instance=None,
        attempt_id="tx",
        checkpoint_id="snapshot",
        commit_permit=CheckpointCommitPermit("tx", 1, b"permit"),
        cut=CheckpointCut.for_step("tx", 5),
        spmd_id="train",
        rank=0,
        source_topology=topology,
        component_id="state",
    )
    component = SafeTensorsCheckpointComponent("state", save, restore)
    await component.open(
        CheckpointRuntimeContext(
            CheckpointRuntimeRole.WORKER, str(tmp_path), "train", 0
        )
    )
    await component.prepare_save(save_session)
    prepared = await component.save(save_session)
    await component.finish_save(save_session)
    publication = await component.commit_save(
        CommitSaveSession(
            instance=save_session.instance,
            attempt_id=save_session.attempt_id,
            checkpoint_id=save_session.checkpoint_id,
            commit_permit=save_session.commit_permit,
            cut=save_session.cut,
            spmd_id=save_session.spmd_id,
            rank=save_session.rank,
            source_topology=save_session.source_topology,
            component_id=save_session.component_id,
            worker_results={0: prepared},
        )
    )
    await component.restore(
        RestoreSession(
            instance=None,
            checkpoint_id=save_session.checkpoint_id,
            cut=save_session.cut,
            spmd_id=save_session.spmd_id,
            rank=save_session.rank,
            saved_topology=topology,
            restore_topology=topology,
            component_id=save_session.component_id,
            component_checkpoint=publication,
        )
    )
    await component.close()

    assert isinstance(restored[0]["value"], np.ndarray)
    np.testing.assert_array_equal(restored[0]["value"], np.array([5]))


def test_safetensors_round_trips_all_native_and_extended_dlpack_dtypes(tmp_path):
    pytest.importorskip("safetensors")
    import ml_dtypes
    from fluxway.common.tensor.dlpack import DLPackCompatibleNDArray

    state: dict[str, object] = {
        "u8": np.array([0, 127, 255], dtype=np.uint8),
        "i8": np.array([-128, 0, 127], dtype=np.int8),
        "u16": np.array([0, 65535], dtype=np.uint16),
        "i16": np.array([-32768, 32767], dtype=np.int16),
        "flag": np.array([True, False, True], dtype=np.bool_),
        "bf16": np.array([[1.0, -2.5], [4.0, 0.5]], dtype=ml_dtypes.bfloat16),
        "c64": np.array([1.5 - 2.0j, 0.0 + 3.25j], dtype=np.complex64),
        "c128": np.array([1e-12 + 1e12j, -4.5 + 0.0j], dtype=np.complex128),
        "c64_scalar": np.array(2.5 - 1.5j, dtype=np.complex64),
        "bf16_empty": np.empty((0, 3), dtype=ml_dtypes.bfloat16),
        "fp8_e4m3": np.array([0.0, 1.0, 2.0, 4.0], dtype=ml_dtypes.float8_e4m3fn),
        "fp8_e5m2": np.array([0.0, 1.0, 2.0, 4.0], dtype=ml_dtypes.float8_e5m2),
        "meta": {"step": 9},
    }

    torch = pytest.importorskip("torch")
    state["torch_bf16"] = torch.tensor(
        [1.0, -3.5], dtype=torch.bfloat16, requires_grad=True
    )
    state["torch_fp8"] = torch.tensor([1.0, 2.0], dtype=torch.float32).to(
        torch.float8_e4m3fn
    )

    tensors = tmp_path / "state.safetensors"
    metadata = tmp_path / "state.meta.json"

    save_worker_state(state, str(tensors), str(metadata))
    restored = load_worker_state(str(tensors), str(metadata))

    assert restored["meta"] == {"step": 9}
    for key in (
        "u8",
        "i8",
        "u16",
        "i16",
        "flag",
        "bf16",
        "c64",
        "c128",
        "c64_scalar",
        "bf16_empty",
        "fp8_e4m3",
        "fp8_e5m2",
    ):
        expected = state[key]
        actual = restored[key]
        assert isinstance(expected, np.ndarray)
        assert isinstance(actual, np.ndarray)
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        if expected.size > 0:
            np.testing.assert_array_equal(
                actual.reshape(-1).view(np.uint8),
                expected.reshape(-1).view(np.uint8),
            )
    assert isinstance(restored["bf16"], DLPackCompatibleNDArray)
    assert isinstance(restored["fp8_e4m3"], DLPackCompatibleNDArray)
    assert restored["torch_bf16"].dtype == np.dtype(ml_dtypes.bfloat16)
    assert restored["torch_fp8"].dtype == np.dtype(ml_dtypes.float8_e4m3fn)


def test_safetensors_rejects_reserved_dtype_metadata_key(tmp_path):
    pytest.importorskip("safetensors")
    with pytest.raises(ValueError, match="__fluxway_tensor_dtypes__"):
        save_worker_state(
            {"__fluxway_tensor_dtypes__": {}},
            str(tmp_path / "state.safetensors"),
            str(tmp_path / "state.meta.json"),
        )


def test_safetensors_missing_tensors_stale_overwrite_and_bytes_rejected(tmp_path):
    pytest.importorskip("safetensors")
    tensors = tmp_path / "state.safetensors"
    metadata = tmp_path / "state.meta.json"

    with pytest.raises(ValueError, match="__fluxway_has_tensors__"):
        save_worker_state(
            {"__fluxway_has_tensors__": True}, str(tensors), str(metadata)
        )
    with pytest.raises(TypeError, match="non-serializable"):
        save_worker_state({"raw": b"abc"}, str(tensors), str(metadata))

    # Save with tensor -> unlink tensors file -> load must fail fast (not silently return {})
    save_worker_state(
        {"w": np.arange(4, dtype=np.float32), "step": 3},
        str(tensors),
        str(metadata),
    )
    assert tensors.exists()
    tensors.unlink()
    with pytest.raises(FileNotFoundError, match="tensors file not found"):
        load_worker_state(str(tensors), str(metadata))

    # Overwriting a tensor checkpoint with metadata-only state must unlink stale .safetensors
    save_worker_state(
        {"w": np.arange(4, dtype=np.float32), "step": 4},
        str(tensors),
        str(metadata),
    )
    assert tensors.exists()
    save_worker_state({"step": 5}, str(tensors), str(metadata))
    assert not tensors.exists()
    assert load_worker_state(str(tensors), str(metadata)) == {"step": 5}
