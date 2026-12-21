"""Zero-pickle native peer handle backed by a worker-shared AxonRuntime."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from fluxway.common.tensor.dlpack import ensure_dlpack_compatible_ndarray
from fluxway.rpc.contracts import (
    PayloadDeviceClass,
    TransportFrameEnvelope,
    coerce_payload_device_class,
)
from fluxway.rpc.transports.axon.codec import (
    FLUXWAY_AXON_CONTROL_FN_ID,
    FLUXWAY_AXON_TRANSPORT_FRAMES_FN_ID,
    PackedHeterogeneousBatch,
    encode_batch_for_axon_raw,
    pack_heterogeneous_batch,
)
from fluxway.rpc.transports.axon.config import AxonCompletionMode

_DEFAULT_AXON_SESSION_ID = 0


class AxonNativePeerHandle:
    """Zero-pickle peer handle backed by a worker-shared execution-ucx AxonRuntime."""

    __slots__ = (
        "_axon_mod",
        "_runtime",
        "_peer_worker_name",
        "payload_device_class",
        "completion_mode",
        "supports_heterogeneous_host_metadata",
        "poll_wake_queue",
        "_request_id_counter",
        "_request_header_cls",
        "_invoke_raw_fn",
        "_invoke_fn",
        "wait_cuda_event",
        "get_cuda_stream",
        "cuda_stream",
    )

    def __init__(
        self,
        *,
        axon_mod: Any,
        runtime: Any,
        peer_worker_name: str,
        payload_device_class: PayloadDeviceClass | str,
        allow_heterogeneous_host_metadata: bool = True,
    ) -> None:
        self._axon_mod = axon_mod
        self._runtime = runtime
        self._peer_worker_name = peer_worker_name
        self.payload_device_class = coerce_payload_device_class(
            payload_device_class
        ).value
        self.completion_mode = AxonCompletionMode.RECEIVER_SUCCESS.value
        self.supports_heterogeneous_host_metadata = allow_heterogeneous_host_metadata
        self.poll_wake_queue = getattr(axon_mod, "_process_wake_queue", None)
        self._request_id_counter = 0
        request_header_cls = getattr(axon_mod, "RpcRequestHeader", None)
        if not callable(request_header_cls):
            raise TypeError(
                "Axon module must expose callable RpcRequestHeader for invoke_raw."
            )
        self._request_header_cls: Callable[[], Any] = request_header_cls
        self._invoke_raw_fn = runtime.invoke_raw
        self._invoke_fn = runtime.invoke
        self.wait_cuda_event = getattr(runtime, "wait_cuda_event", None)
        self.get_cuda_stream = getattr(runtime, "get_cuda_stream", None)
        self.cuda_stream = getattr(runtime, "cuda_stream", None)

    def invoke_transport_frames(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
        payload_device_class_name: str,
        sender_spmd_index: int,
        *,
        packed: PackedHeterogeneousBatch | None = None,
    ) -> Any:
        if packed is not None:
            batch = packed
        else:
            device_cls = coerce_payload_device_class(payload_device_class_name)
            batch = pack_heterogeneous_batch(
                frames,
                expected_device_class=device_cls,
                allow_host_metadata_with_cuda=self.supports_heterogeneous_host_metadata,
                transport_name="Axon",
            )
        (
            meta_i32,
            table_lengths_i32,
            all_i32,
            all_i64,
            host_meta_desc_i64,
            host_meta_bytes_u8,
        ) = encode_batch_for_axon_raw(
            frames,
            batch,
            sender_spmd_index=sender_spmd_index,
        )

        self._request_id_counter += 1
        req_header = self._request_header_cls()
        req_header.function_id = FLUXWAY_AXON_TRANSPORT_FRAMES_FN_ID
        req_header.session_id = _DEFAULT_AXON_SESSION_ID
        req_header.request_id = self._request_id_counter
        req_header.workflow_id = sender_spmd_index
        req_header.AddParam(meta_i32)
        req_header.AddParam(table_lengths_i32)
        req_header.AddParam(all_i32)
        req_header.AddParam(all_i64)
        req_header.AddParam(host_meta_desc_i64)
        req_header.AddParam(host_meta_bytes_u8)

        bulk_payload: Any = None
        if len(batch.bulk_tensors) == 1:
            t = batch.bulk_tensors[0]
            bulk_payload = (
                ensure_dlpack_compatible_ndarray(t) if isinstance(t, np.ndarray) else t
            )
        elif len(batch.bulk_tensors) > 1:
            bulk_payload = [
                ensure_dlpack_compatible_ndarray(t) if isinstance(t, np.ndarray) else t
                for t in batch.bulk_tensors
            ]

        return self._invoke_raw_fn(
            worker_name=self._peer_worker_name,
            request_header=req_header,
            payload=bulk_payload,
        )

    def invoke_control(
        self,
        op_name: str,
        step: int,
        names: list[str],
        values: list[Any],
        sender_spmd_index: int,
    ) -> Any:
        return self._invoke_fn(
            op_name,
            step,
            names,
            values,
            sender_spmd_index,
            worker_name=self._peer_worker_name,
            session_id=_DEFAULT_AXON_SESSION_ID,
            function=FLUXWAY_AXON_CONTROL_FN_ID,
            workflow_id=sender_spmd_index,
        )


__all__ = ["AxonNativePeerHandle"]
