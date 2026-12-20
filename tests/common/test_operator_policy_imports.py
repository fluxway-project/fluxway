import fluxway
from fluxway.common.graph import policy as operator_policy
from fluxway.common import types as common_types
from fluxway.common.types import configs


TOP_LEVEL_POLICY_NAMES = (
    "AsyncPolicy",
    "InputBarrierConfig",
    "PeriodicInputBarrierConfig",
    "SchedulePolicy",
    "StandardInputBarrierConfig",
    "StatePolicy",
)

INTERNAL_POLICY_NAMES = (
    "ArgumentType",
    "InputBarrierType",
)

POLICY_NAMES = TOP_LEVEL_POLICY_NAMES + INTERNAL_POLICY_NAMES


def test_operator_policies_have_one_import_path():
    for name in POLICY_NAMES:
        policy_type = getattr(operator_policy, name)
        assert policy_type.__module__ == "fluxway.common.graph.policy"
        assert not hasattr(configs, name)
        assert not hasattr(common_types, name)
    for name in TOP_LEVEL_POLICY_NAMES:
        assert getattr(fluxway, name) is getattr(operator_policy, name)
        assert name in fluxway.__all__
    for name in INTERNAL_POLICY_NAMES:
        assert not hasattr(fluxway, name)
