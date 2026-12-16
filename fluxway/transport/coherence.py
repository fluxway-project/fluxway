from __future__ import annotations

from fluxway.common.coherence import CoherenceAction
from fluxway.common.tensor.ragged import RAGGED_META_LEVEL_MASK, RAGGED_META_LEVEL_SHIFT


LAYOUT_FLAG_MASK = 0xFF
LAYOUT_FLAG_RAGGED = 0x01
LAYOUT_FLAG_ORIGIN = 0x02
LAYOUT_FLAG_COMPACT_ORIGIN = 0x04
LAYOUT_FLAG_NON_CANONICAL_PLACEMENT = 0x08
TENSOR_KIND_SHIFT = 16
TENSOR_KIND_MASK = 0x3
COHERENCE_ACTION_SHIFT = 20
COHERENCE_ACTION_MASK = 0xF
ALLOWED_LAYOUT_STATE_MASK = LAYOUT_FLAG_MASK | (
    RAGGED_META_LEVEL_MASK << RAGGED_META_LEVEL_SHIFT
)
_KNOWN_STATE_FLAGS_MASK = (
    ALLOWED_LAYOUT_STATE_MASK
    | (TENSOR_KIND_MASK << TENSOR_KIND_SHIFT)
    | (COHERENCE_ACTION_MASK << COHERENCE_ACTION_SHIFT)
)
RESERVED_MASK = 0xFFFFFFFF & ~_KNOWN_STATE_FLAGS_MASK
I32_MAX = (1 << 31) - 1


def pack_entry_state_flags(
    layout_state: int,
    tensor_kind: int,
    coherence_action: CoherenceAction,
) -> int:
    _require_i32(layout_state, "layout_state")
    if layout_state & ~ALLOWED_LAYOUT_STATE_MASK:
        raise ValueError(f"layout_state contains unsupported bits: {layout_state:#x}.")
    _require_enum_code(tensor_kind, "tensor_kind", TENSOR_KIND_MASK)
    if not isinstance(coherence_action, CoherenceAction):
        raise TypeError(
            "coherence_action must be CoherenceAction, "
            f"got {type(coherence_action).__name__}."
        )
    value = (
        layout_state
        | (tensor_kind << TENSOR_KIND_SHIFT)
        | (int(coherence_action) << COHERENCE_ACTION_SHIFT)
    )
    _require_i32(value, "entry_state_flags")
    return value


def unpack_entry_state_flags(state_flags: int) -> tuple[int, int, CoherenceAction]:
    """Validate and unpack (layout_state, tensor_kind, coherence_action) in one pass."""
    _require_i32(state_flags, "state_flags")
    if state_flags & RESERVED_MASK:
        raise ValueError(f"state_flags has reserved bits set: {state_flags:#x}.")
    layout_state = state_flags & ALLOWED_LAYOUT_STATE_MASK
    tensor_kind = (state_flags >> TENSOR_KIND_SHIFT) & TENSOR_KIND_MASK
    action = CoherenceAction(
        (state_flags >> COHERENCE_ACTION_SHIFT) & COHERENCE_ACTION_MASK
    )
    return layout_state, tensor_kind, action


def entry_layout_state(state_flags: int) -> int:
    layout_state, _, _ = unpack_entry_state_flags(state_flags)
    return layout_state


def entry_tensor_kind(state_flags: int) -> int:
    _, tensor_kind, _ = unpack_entry_state_flags(state_flags)
    return tensor_kind


def entry_coherence_action(state_flags: int) -> CoherenceAction:
    _, _, action = unpack_entry_state_flags(state_flags)
    return action


def _require_i32(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < 0 or value > I32_MAX:
        raise OverflowError(f"{name}={value} is outside [0, {I32_MAX}].")


def _require_enum_code(value: int, name: str, maximum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}.")
    if value < 0 or value > maximum:
        raise ValueError(f"{name}={value} is outside [0, {maximum}].")
