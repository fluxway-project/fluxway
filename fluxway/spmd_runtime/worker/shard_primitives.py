"""Zero-dependency Layer-0 shard payload primitives (SSOT for mailbox & assembly)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fluxway.common.tensor.index_descriptor import (
    ContinuousIndex,
    ExplicitIndex,
    IndexDescriptor,
)
from fluxway.common.tensor.ragged import ragged_level_count
from fluxway.common.tensor.transport_tensor import Scalar
from fluxway.transport.coherence import (
    LAYOUT_FLAG_COMPACT_ORIGIN,
    LAYOUT_FLAG_ORIGIN,
)


class TransportShardBase:
    """Zero-overhead marker base for typed transport shard views."""

    __slots__ = ()

    global_shape: tuple[int, ...] | None

    @property
    def flat_values(self) -> Any:
        raise NotImplementedError

    @property
    def routing_indices_materialized(self) -> Any | None:
        raise NotImplementedError


def unwrap_payload(payload: Any) -> Any:
    return payload.tensor if isinstance(payload, Scalar) else payload


def slice_leading_valid(payload: Any, valid_count: int) -> Any:
    shape = payload.shape
    if not shape:
        return payload
    leading = int(shape[0])
    if valid_count < 0 or valid_count > leading:
        raise ValueError(
            f"Payload valid_count={valid_count} out of bounds for leading dimension {leading}."
        )
    if leading != valid_count:
        return payload[:valid_count]
    return payload


def extract_origin_descriptor(
    *,
    payloads: Sequence[Any],
    valid_counts: Sequence[int],
    meta_state: int,
    compact_params: tuple[int, ...] | None,
) -> IndexDescriptor | None:
    has_origin = bool(meta_state & LAYOUT_FLAG_ORIGIN)
    has_compact = bool(meta_state & LAYOUT_FLAG_COMPACT_ORIGIN)
    if has_origin and has_compact:
        raise ValueError(
            "Transport shard cannot carry both explicit and compact origin metadata."
        )
    if has_compact:
        if compact_params is None:
            raise ValueError("Transport shard is missing compact origin metadata.")
        return ContinuousIndex.from_compact_params(list(compact_params))
    if has_origin:
        origin_idx = 1 + ragged_level_count(meta_state)
        if origin_idx >= len(payloads):
            raise ValueError("Transport shard is missing origin payload.")
        origin_arr = slice_leading_valid(
            unwrap_payload(payloads[origin_idx]), valid_counts[origin_idx]
        )
        return ExplicitIndex(origin_arr)
    return None


__all__ = [
    "TransportShardBase",
    "extract_origin_descriptor",
    "slice_leading_valid",
    "unwrap_payload",
]
