from fluxway.common.types.checkpoint import RestoreTopologyMode
from fluxway.control_plane.checkpointer.orbax_component import OrbaxCheckpointComponent


def test_orbax_declares_global_reshard_and_requires_restore_layout():
    async def save(module, context):
        return {}

    async def restore(module, state, context):
        return None

    async def layout(module, context):
        return {}

    component = OrbaxCheckpointComponent("dense", save, restore, layout)
    restore_spec = component.descriptor.restore
    assert restore_spec is not None
    assert restore_spec.topology is RestoreTopologyMode.GLOBAL_RESHARD
