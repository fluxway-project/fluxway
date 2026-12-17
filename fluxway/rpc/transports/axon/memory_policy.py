"""Header-aware Axon RNDV memory policy for zero-copy RDMA direct placement."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fluxway.common.tensor.backend.base import allocate_mutable_buffer
from fluxway.common.tensor.dlpack import resolve_visible_cuda_device_index
from fluxway.common.tensor.dtype import DTypeRegistry
from fluxway.rpc.contracts import (
    PayloadDeviceClass,
    ReservedTargetSlice,
    WorkerTransportContext,
)
from fluxway.rpc.primitives import is_payload_contiguous
from fluxway.rpc.transports.axon.codec import (
    SLOT_TAG_BULK_TENSOR,
    decode_headers_from_axon_raw,
    decode_slot_map_frames,
)


def _allocate_axon_default_buffer(
    meta: Any,
    *,
    worker_ctx: WorkerTransportContext,
) -> Any | None:
    shape = getattr(meta, "shape", None)
    dtype = getattr(meta, "dtype", None)
    if shape is None or dtype is None:
        return None
    device_str = (
        f"cuda:{resolve_visible_cuda_device_index(worker_ctx.local_rank)}"
        if worker_ctx.payload_device_class is PayloadDeviceClass.CUDA
        else "cpu"
    )
    return allocate_mutable_buffer(
        tuple(int(d) for d in shape),
        dtype,
        zero_init=False,
        device_str=device_str,
        backend_name=worker_ctx.backend_name,
    )


class AxonDirectPlacementMemoryPolicy:
    """Header-aware Axon RNDV memory_policy enabling 0-copy RDMA direct placement."""

    __slots__ = ("_worker_ctx", "_placement_provider")

    def __init__(self, worker_ctx: WorkerTransportContext) -> None:
        if worker_ctx.placement_provider is None:
            raise ValueError(
                "AxonDirectPlacementMemoryPolicy requires worker_ctx.placement_provider."
            )
        self._worker_ctx = worker_ctx
        self._placement_provider = worker_ctx.placement_provider

    def _rollback(
        self, reservations_per_frame: list[dict[int, ReservedTargetSlice]]
    ) -> None:
        for frame_res in reservations_per_frame:
            if frame_res:
                self._placement_provider.release_reservations(frame_res)

    def reserve_bulk_buffers(
        self,
        request_params: Sequence[Any],
        tensor_metas: Sequence[Any],
    ) -> list[Any] | None:
        _, headers, slot_map, _, expected_bulk_count = decode_headers_from_axon_raw(
            request_params[0],
            request_params[1],
            request_params[2],
            request_params[3],
        )
        decoded_frames = decode_slot_map_frames(slot_map, len(headers))
        bulk_to_frame_seg: dict[int, tuple[int, int]] = {}
        for frame_idx, frame_pairs in enumerate(decoded_frames):
            for seg_idx, (tag, mapped_idx) in enumerate(frame_pairs):
                if tag == SLOT_TAG_BULK_TENSOR:
                    bulk_to_frame_seg[mapped_idx] = (frame_idx, seg_idx)

        reservations_per_frame: list[dict[int, ReservedTargetSlice]] = []
        try:
            for header in headers:
                reservations_per_frame.append(
                    self._placement_provider.reserve_for_frame(
                        header, prefer_torch_tensor=False
                    )
                )

            buffers: list[Any] = []
            for bulk_idx in range(expected_bulk_count):
                meta = tensor_metas[bulk_idx] if bulk_idx < len(tensor_metas) else None
                mapping = bulk_to_frame_seg.get(bulk_idx)
                reserved = (
                    reservations_per_frame[mapping[0]].get(mapping[1])
                    if mapping is not None
                    else None
                )
                if reserved is not None:
                    buf = reserved.buffer
                    if not is_payload_contiguous(buf, transport_name="Axon direct"):
                        raise ValueError(
                            "Axon direct-placement reserved buffer must be contiguous."
                        )
                    if meta is not None:
                        meta_shape = getattr(meta, "shape", None)
                        meta_dtype = getattr(meta, "dtype", None)
                        if meta_shape is not None and tuple(
                            int(d) for d in buf.shape
                        ) != tuple(int(d) for d in meta_shape):
                            raise ValueError(
                                "Axon direct-placement reserved buffer shape mismatch: "
                                f"reserved={tuple(int(d) for d in buf.shape)} "
                                f"meta={tuple(int(d) for d in meta_shape)}."
                            )
                        if (
                            meta_dtype is not None
                            and DTypeRegistry.resolve(buf.dtype).name
                            != DTypeRegistry.resolve(meta_dtype).name
                        ):
                            raise ValueError(
                                "Axon direct-placement reserved buffer dtype mismatch: "
                                f"reserved={DTypeRegistry.resolve(buf.dtype).name!r} "
                                f"meta={DTypeRegistry.resolve(meta_dtype).name!r}."
                            )
                    buffers.append(buf)
                    continue
                default_buf = (
                    _allocate_axon_default_buffer(meta, worker_ctx=self._worker_ctx)
                    if meta is not None
                    else None
                )
                if default_buf is None:
                    self._rollback(reservations_per_frame)
                    return None
                buffers.append(default_buf)
            return buffers
        except BaseException:
            self._rollback(reservations_per_frame)
            raise

    def __call__(self, first_arg: Any, second_arg: Any = None) -> Any:
        if second_arg is not None:
            return self.reserve_bulk_buffers(first_arg, second_arg)
        if not isinstance(first_arg, Sequence):
            return None
        allocated = [
            _allocate_axon_default_buffer(meta, worker_ctx=self._worker_ctx)
            for meta in first_arg
        ]
        if any(buf is None for buf in allocated):
            return None
        return allocated


__all__ = [
    "AxonDirectPlacementMemoryPolicy",
    "_allocate_axon_default_buffer",
]
