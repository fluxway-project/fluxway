"""Optional community Ray Direct Transport (RDT) subpackage (lazy, zero side effects)."""

from __future__ import annotations

from fluxway.rpc.transports.ray.rdt.bridge import (
    RdtEgressAdapter,
    RdtExportHandle,
    RdtIngressAdapter,
    create_sync_rdt_proxy_class,
)
from fluxway.rpc.transports.ray.rdt.codec import (
    ProducerRetentionGuard,
    RayRdtCodec,
    RayRdtSegmentSlice,
    VALID_RDT_ORIGIN_FRAMEWORKS,
    decode_rdt_tensor,
    to_rdt_torch_tensor,
)
from fluxway.rpc.transports.ray.rdt.config import (
    NIXL_FETCH_EXECUTOR,
    RayRdtConfig,
    RdtBackendCapabilities,
    get_rdt_backend_capabilities,
    import_rdt_util,
    register_rdt_backend_capabilities,
    validate_one_sided_rdt_backend,
)
from fluxway.rpc.transports.ray.rdt.dataplane import (
    RayRdtDataPlane,
    RayRdtServerEndpoint,
    RayRdtTransportPlugin,
)

__all__ = [
    "NIXL_FETCH_EXECUTOR",
    "ProducerRetentionGuard",
    "RayRdtCodec",
    "RayRdtConfig",
    "RayRdtDataPlane",
    "RayRdtSegmentSlice",
    "RayRdtServerEndpoint",
    "RayRdtTransportPlugin",
    "RdtBackendCapabilities",
    "RdtEgressAdapter",
    "RdtExportHandle",
    "RdtIngressAdapter",
    "VALID_RDT_ORIGIN_FRAMEWORKS",
    "create_sync_rdt_proxy_class",
    "decode_rdt_tensor",
    "get_rdt_backend_capabilities",
    "import_rdt_util",
    "register_rdt_backend_capabilities",
    "to_rdt_torch_tensor",
    "validate_one_sided_rdt_backend",
]
