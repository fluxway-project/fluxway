"""Community One-Sided Ray Direct Transport (RDT) endpoint, dataplane, and plugin."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import fields as dataclass_fields
from typing import Any

from fluxway.common.runtime.transport import (
    DEFAULT_RAY_RDT_BACKEND,
    DEFAULT_RAY_RDT_MIN_BYTES,
    DEFAULT_RAY_RDT_WAIT_FREED_TIMEOUT_S,
)
from fluxway.common.tensor.dlpack import resolve_visible_cuda_device_index
from fluxway.rpc.contracts import (
    DataPlaneServerEndpoint,
    DataPlaneTransportPlugin,
    PayloadDeviceClass,
    PeerEndpointDescriptor,
    TransportConfig,
    TransportFrameEnvelope,
    WorkerTransportContext,
    extract_transport_options,
)
from fluxway.rpc.transports.ray.base import RayRpcDataPlane, RayRpcServerEndpoint
from fluxway.rpc.transports.ray.rdt.codec import RayRdtCodec
from fluxway.rpc.transports.ray.rdt.config import (
    RayRdtConfig,
    get_rdt_backend_capabilities,
    validate_one_sided_rdt_backend,
    validate_rdt_runtime,
)


class RayRdtServerEndpoint(RayRpcServerEndpoint):
    """Ray RDT endpoint handling optional memory pool pre-registration on start."""

    __slots__ = ("_config", "_normalized_backend")

    def __init__(
        self,
        worker_ctx: WorkerTransportContext,
        config: RayRdtConfig,
    ) -> None:
        try:
            normalized = validate_one_sided_rdt_backend(config.rdt_backend)
        except (RuntimeError, ValueError) as exc:
            exc.add_note(
                f"Ray RDT receiver spmd_id={worker_ctx.spmd_id!r}, "
                f"rank={worker_ctx.rank}, backend={config.rdt_backend!r}."
            )
            raise
        super().__init__(
            "ray_rdt",
            worker_ctx,
            extra_meta={
                "rdt_backend": normalized,
                "target_device": config.target_device,
            },
        )
        self._config = config
        self._normalized_backend = normalized

    async def start(
        self,
        *,
        on_raw_frames: Callable[
            [tuple[TransportFrameEnvelope, ...]], Awaitable[tuple[int, ...]]
        ],
        on_control: Callable[[str, int, list[str], list[Any]], Awaitable[Any]],
    ) -> None:
        await validate_rdt_runtime(
            self._normalized_backend,
            endpoint=(
                f"on receiver spmd_id={self._worker_ctx.spmd_id!r}, "
                f"rank={self._worker_ctx.rank}"
            ),
        )
        await super().start(on_raw_frames=on_raw_frames, on_control=on_control)
        pool_bytes = self._config.register_memory_pool_bytes
        if not pool_bytes:
            return
        caps = get_rdt_backend_capabilities(self._normalized_backend)
        if not caps.supports_memory_pool or caps.register_memory_pool is None:
            raise ValueError(
                f"register_memory_pool_bytes={pool_bytes} is unsupported for "
                f"Ray RDT backend {self._normalized_backend!r}."
            )
        register_pool = caps.register_memory_pool

        def _register_pool() -> None:
            import torch

            if self._worker_ctx.payload_device_class is PayloadDeviceClass.CUDA:
                cuda_idx = resolve_visible_cuda_device_index(
                    self._worker_ctx.local_rank
                )
                device = torch.device(f"cuda:{cuda_idx}")
            else:
                device = torch.device("cpu")
            register_pool(pool_bytes, device)

        await asyncio.to_thread(_register_pool)


class RayRdtDataPlane(RayRpcDataPlane):
    """Community One-Sided Ray Direct Transport DataPlaneSender."""

    __slots__ = ("_rdt_codec", "preserve_host_payloads")

    @classmethod
    def from_config(
        cls,
        handle: Any,
        sender_spmd_index: int,
        *,
        object_store_threshold_bytes: int | None = None,
        transport_config: TransportConfig | None = None,
    ) -> RayRdtDataPlane:
        if transport_config is not None:
            if not isinstance(transport_config, RayRdtConfig):
                raise TypeError(
                    f"RayRdtDataPlane.from_config requires RayRdtConfig, "
                    f"got {type(transport_config).__name__}."
                )
            return cls(
                handle, sender_spmd_index=sender_spmd_index, config=transport_config
            )
        min_bytes = (
            object_store_threshold_bytes
            if object_store_threshold_bytes is not None
            else DEFAULT_RAY_RDT_MIN_BYTES
        )
        return cls(
            handle,
            sender_spmd_index=sender_spmd_index,
            config=RayRdtConfig(
                rdt_backend=DEFAULT_RAY_RDT_BACKEND,
                min_bytes=min_bytes,
                wait_freed_timeout_s=DEFAULT_RAY_RDT_WAIT_FREED_TIMEOUT_S,
            ),
        )

    def __init__(
        self,
        handle: Any,
        sender_spmd_index: int,
        *,
        config: RayRdtConfig | None = None,
    ) -> None:
        self._rdt_codec = RayRdtCodec(config if config is not None else RayRdtConfig())
        self.preserve_host_payloads = get_rdt_backend_capabilities(
            self._rdt_codec.backend
        ).preserve_host_payloads
        super().__init__(
            handle, sender_spmd_index=sender_spmd_index, codec=self._rdt_codec
        )

    @property
    def backend(self) -> str:
        return self._rdt_codec.backend

    def __repr__(self) -> str:
        return (
            f"RayRdtDataPlane(handle={self._handle}, "
            f"backend={self.backend}, min_bytes={self._rdt_codec.min_bytes})"
        )


class RayRdtTransportPlugin(DataPlaneTransportPlugin):
    name = "ray_rdt"
    _ALLOWED_KEYS = frozenset(
        f.name for f in dataclass_fields(RayRdtConfig) if f.name != "transport_type"
    )

    def build_config(
        self,
        *,
        sender_options: Mapping[str, Any] | None = None,
        receiver_options: Mapping[str, Any] | None = None,
        legacy_object_store_threshold_bytes: int | None = None,
    ) -> RayRdtConfig:
        del legacy_object_store_threshold_bytes
        kwargs = extract_transport_options(
            sender_options,
            receiver_options,
            allowed_keys=self._ALLOWED_KEYS,
            transport_name="ray_rdt",
        )
        return RayRdtConfig(**kwargs)

    def create_server_endpoint(
        self,
        worker_ctx: WorkerTransportContext,
        config: TransportConfig,
    ) -> RayRdtServerEndpoint:
        if not isinstance(config, RayRdtConfig):
            raise TypeError(
                f"RayRdtTransportPlugin requires RayRdtConfig, got {type(config).__name__}."
            )
        return RayRdtServerEndpoint(worker_ctx, config)

    async def connect_peer(
        self,
        local_endpoint: DataPlaneServerEndpoint | None,
        peer: PeerEndpointDescriptor,
        *,
        sender_spmd_index: int,
        config: TransportConfig,
    ) -> RayRdtDataPlane:
        del local_endpoint
        if not isinstance(config, RayRdtConfig):
            raise TypeError(
                f"RayRdtTransportPlugin requires RayRdtConfig, got {type(config).__name__}."
            )
        link = RayRdtDataPlane(
            peer.control_handle,
            sender_spmd_index=sender_spmd_index,
            config=config,
        )
        local_backend = link.backend
        peer_backend = peer.endpoint_meta.get("rdt_backend")
        if peer_backend is not None:
            normalized_peer = validate_one_sided_rdt_backend(str(peer_backend))
            if normalized_peer != local_backend:
                raise ValueError(
                    f"Ray RDT backend mismatch: local={local_backend!r} vs "
                    f"peer(spmd_id={peer.spmd_id!r}, rank={peer.rank})={normalized_peer!r}."
                )
        await validate_rdt_runtime(
            local_backend,
            endpoint=f"on sender to peer spmd_id={peer.spmd_id!r}, rank={peer.rank}",
        )
        return link


__all__ = [
    "RayRdtDataPlane",
    "RayRdtServerEndpoint",
    "RayRdtTransportPlugin",
]
