"""AxonDataPlane: primary high-performance UCX/RDMA data-plane transport package."""

from __future__ import annotations

from fluxway.rpc.transports.axon.codec import (
    FLUXWAY_AXON_CONTROL_FN_ID,
    FLUXWAY_AXON_TRANSPORT_FRAMES_FN_ID,
    SLOT_TAG_BULK_TENSOR,
    SLOT_TAG_HOST_INLINE,
    PackedHeterogeneousBatch,
    decode_batch_from_axon_raw,
    decode_headers_from_axon_raw,
    decode_slot_map_frames,
    encode_batch_for_axon_raw,
    pack_heterogeneous_batch,
    unpack_heterogeneous_batch,
)
from fluxway.rpc.transports.axon.config import (
    AxonCompletionMode,
    AxonTransportConfig,
    AxonBulkRetentionStrategy,
    coerce_axon_completion_mode,
)
from fluxway.rpc.transports.axon.dataplane import (
    AxonDataPlane,
    AxonTransportPlugin,
)
from fluxway.rpc.transports.axon.endpoint import AxonServerEndpoint
from fluxway.rpc.transports.axon.memory_policy import (
    AxonDirectBufferMemoryPolicy,
)
from fluxway.rpc.transports.axon.peer_handle import AxonNativePeerHandle

__all__ = [
    "AxonCompletionMode",
    "AxonDataPlane",
    "AxonDirectBufferMemoryPolicy",
    "AxonNativePeerHandle",
    "AxonServerEndpoint",
    "AxonTransportConfig",
    "AxonTransportPlugin",
    "FLUXWAY_AXON_CONTROL_FN_ID",
    "FLUXWAY_AXON_TRANSPORT_FRAMES_FN_ID",
    "PackedHeterogeneousBatch",
    "AxonBulkRetentionStrategy",
    "SLOT_TAG_BULK_TENSOR",
    "SLOT_TAG_HOST_INLINE",
    "coerce_axon_completion_mode",
    "decode_batch_from_axon_raw",
    "decode_headers_from_axon_raw",
    "decode_slot_map_frames",
    "encode_batch_for_axon_raw",
    "pack_heterogeneous_batch",
    "unpack_heterogeneous_batch",
]
