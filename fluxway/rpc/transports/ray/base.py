"""Shared Ray Actor RPC transport skeleton (DRY base for Ray Plasma and Ray RDT)."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import functools
import logging
from typing import Any, Protocol

import ray

from fluxway.common.runtime.transport import validate_non_negative_int
from fluxway.rpc.contracts import (
    DataPlaneCallable,
    DataPlaneServerEndpoint,
    PeerEndpointDescriptor,
    ReceiverIngressCompletion,
    TransportFrameEnvelope,
    TransportMetricsObserver,
    TransportTelemetryAdapter,
    WorkerTransportContext,
)
from fluxway.rpc.primitives import await_future_pinned, capture_cuda_events

logger = logging.getLogger(__name__)


class SegmentOffloadCodec(Protocol):
    """Batch-level segment offload strategy shared by Ray RPC transports (Plasma, RDT)."""

    def encode_batch(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
        *,
        sender_events: tuple[tuple[int, Any], ...],
    ) -> tuple[tuple[TransportFrameEnvelope, ...], Any]: ...

    def needs_thread_offload(
        self, frames: tuple[TransportFrameEnvelope, ...]
    ) -> tuple[bool, bool]: ...

    async def after_delivery(self, retention_token: Any) -> None: ...


async def _await_ray_object_ref(ref: Any) -> Any:
    if not isinstance(ref, ray.ObjectRef):
        raise TypeError(
            f"Ray ObjectRef wait requires ObjectRef, got {type(ref).__name__}."
        )
    try:
        return await ref
    except asyncio.CancelledError:
        ray.cancel(ref, force=False)
        raise


class RayRpcServerEndpoint(DataPlaneServerEndpoint):
    """Symmetric Ray actor endpoint exporting the actor handle for Ray RPC transports."""

    __slots__ = ("_transport_type", "_worker_ctx", "_extra_meta")

    def __init__(
        self,
        transport_type: str,
        worker_ctx: WorkerTransportContext,
        *,
        extra_meta: dict[str, Any] | None = None,
    ) -> None:
        self._transport_type = transport_type
        self._worker_ctx = worker_ctx
        self._extra_meta = dict(extra_meta) if extra_meta else {}

    async def start(
        self,
        *,
        on_raw_frames: Callable[
            [tuple[TransportFrameEnvelope, ...]], Awaitable[tuple[int, ...]]
        ],
        on_control: Callable[[str, int, list[str], list[Any]], Awaitable[Any]],
    ) -> None:
        del on_raw_frames, on_control

    def export_descriptor(self, *, control_handle: Any) -> PeerEndpointDescriptor:
        return PeerEndpointDescriptor(
            transport_type=self._transport_type,
            spmd_id=self._worker_ctx.spmd_id,
            rank=self._worker_ctx.rank,
            control_handle=control_handle,
            payload_device_class=self._worker_ctx.payload_device_class,
            endpoint_meta=self._extra_meta,
        )

    async def stop(self) -> None:
        return None


class RayRpcDataPlane(DataPlaneCallable):
    """Parameterized Ray RPC DataPlane sharing send/offload/shield/control across codecs.

    Subclasses (RayActorDataPlane for Plasma, RayRdtDataPlane for One-Sided RDT)
    supply only a batch-level SegmentOffloadCodec, eliminating ~85% code duplication
    while keeping hot-path dispatch flat via connect-time method binding.
    """

    __slots__ = (
        "_handle",
        "_sender_spmd_code",
        "_codec",
        "_encode_batch",
        "_needs_thread_offload",
        "_after_delivery",
        "_telemetry_adapter",
    )

    def __init__(
        self,
        handle: Any,
        sender_spmd_code: int,
        *,
        codec: SegmentOffloadCodec,
    ) -> None:
        self._handle = handle
        self._sender_spmd_code = validate_non_negative_int(
            sender_spmd_code, field_name="sender_spmd_code"
        )
        self._codec = codec
        self._encode_batch = codec.encode_batch
        self._needs_thread_offload = codec.needs_thread_offload
        self._after_delivery = codec.after_delivery
        self._telemetry_adapter = TransportTelemetryAdapter(
            clock_mode="ray",
            receive_frames_profiled=self.receive_transport_frames_profiled,
        )

    def telemetry_adapter(self) -> TransportTelemetryAdapter:
        return self._telemetry_adapter

    def set_metrics_observer(self, observer: TransportMetricsObserver | None) -> None:
        setter = getattr(self._codec, "set_metrics_observer", None)
        if callable(setter):
            setter(observer)

    def receive_transport_frames(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
    ) -> Awaitable[ReceiverIngressCompletion]:
        return self.receive_transport_frames_profiled(frames, None)

    async def _encode_frames(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
        *,
        offload_to_thread: bool,
        events: tuple[tuple[int, Any], ...],
    ) -> tuple[tuple[TransportFrameEnvelope, ...], Any]:
        if offload_to_thread:
            loop = asyncio.get_running_loop()
            return await await_future_pinned(
                loop.run_in_executor(
                    None,
                    functools.partial(
                        self._encode_batch,
                        frames,
                        sender_events=events,
                    ),
                ),
                pinned=frames,
                owner=type(self).__name__,
                method_name="encode_batch",
            )
        return self._encode_batch(frames, sender_events=events)

    async def receive_transport_frames_profiled(
        self,
        frames: tuple[TransportFrameEnvelope, ...],
        profiler_recorder: Any | None = None,
    ) -> ReceiverIngressCompletion:
        if not frames:
            raise ValueError("receive_transport_frames requires at least one frame.")
        offload_to_thread, has_gpu = self._needs_thread_offload(frames)
        events = (
            tuple(
                pair
                for frame in frames
                for pair in (
                    frame.producer_events or capture_cuda_events(frame.payload_segments)
                )
            )
            if has_gpu
            else ()
        )

        wire_frames: tuple[TransportFrameEnvelope, ...] | None = None
        retention_token: Any = None
        ref: Any = None

        if profiler_recorder is None:
            wire_frames, retention_token = await self._encode_frames(
                frames, offload_to_thread=offload_to_thread, events=events
            )
        else:
            with profiler_recorder.data_plane_ray_payload_serialize(
                frame_count=len(frames),
                payload_count=sum(len(frame.payload_segments) for frame in frames),
            ):
                wire_frames, retention_token = await self._encode_frames(
                    frames, offload_to_thread=offload_to_thread, events=events
                )

        submitted = False
        delivered = False
        try:
            if profiler_recorder is None:
                ref = self._handle.receive_transport_frames.remote(wire_frames)
                submitted = True
                result = await _await_ray_object_ref(ref)
            else:
                with profiler_recorder.data_plane_ray_rpc_submit(
                    frame_count=len(frames)
                ):
                    ref = self._handle.receive_transport_frames.remote(wire_frames)
                    submitted = True
                async with profiler_recorder.data_plane_ray_rpc_wait(
                    frame_count=len(frames)
                ):
                    result = await _await_ray_object_ref(ref)
            delivered = True
        finally:
            wire_frames = None
            ref = None
            if retention_token is not None:
                if submitted:
                    if not delivered:
                        try:
                            await self._after_delivery(retention_token)
                        except BaseException as cleanup_exc:
                            logger.warning(
                                "%s post-submit retention cleanup failed during unwinding: %r",
                                type(self).__name__,
                                cleanup_exc,
                            )
                else:
                    release_fn = getattr(retention_token, "release_ref", None)
                    if callable(release_fn):
                        release_fn()

        if retention_token is not None:
            await self._after_delivery(retention_token)
        return ReceiverIngressCompletion(result)

    async def receive_control(
        self, op_name: str, step: int, names: list[str], values: list[Any]
    ) -> Any:
        ref = self._handle.receive_control.remote(op_name, step, names, values)
        return await _await_ray_object_ref(ref)


__all__ = [
    "RayRpcDataPlane",
    "RayRpcServerEndpoint",
    "SegmentOffloadCodec",
    "_await_ray_object_ref",
]
