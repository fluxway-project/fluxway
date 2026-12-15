"""Single source of truth for SPMD worker process environment variable injection."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from enum import StrEnum
import os
from typing import Any


class WorkerEnvMode(StrEnum):
    """Controls which rank-identity environment variables are injected into worker processes.

    - ``NONE``: Do not inject any rank environment variables.
    - ``FLUXWAY_ONLY`` (default): Inject ``FLUXWAY_*`` rank/topology variables only,
      avoiding any collision with external distributed frameworks.
    - ``TORCH_COMPAT``: Inject all ``FLUXWAY_*`` variables plus standard PyTorch /
      Triton / NCCL process environment variables (``RANK``, ``WORLD_SIZE``,
      ``LOCAL_RANK``, ``LOCAL_WORLD_SIZE``, ``GROUP_RANK``, ``ROLE_RANK``, and
      ``MASTER_ADDR`` / ``MASTER_PORT`` once ``rank0_address`` is resolved).
    """

    NONE = "none"
    FLUXWAY_ONLY = "fluxway_only"
    TORCH_COMPAT = "torch_compat"


def coerce_worker_env_mode(mode: WorkerEnvMode | str) -> WorkerEnvMode:
    """Validate and coerce a ``WorkerEnvMode`` enum or string value."""
    if isinstance(mode, WorkerEnvMode):
        return mode
    try:
        return WorkerEnvMode(mode)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported worker_env_mode {mode!r}; expected one of "
            f"{[item.value for item in WorkerEnvMode]!r}."
        ) from exc


def split_rank0_host_port(rank0_address: str) -> tuple[str, str]:
    """Parse an IPv4 ``host:port`` or bracketed IPv6 ``[host]:port`` endpoint."""
    if not isinstance(rank0_address, str):
        raise TypeError(
            f"rank0_address must be str, got {type(rank0_address).__name__}."
        )
    address = rank0_address.strip()
    if not address:
        raise ValueError("rank0_address must be non-empty.")
    if address.startswith("["):
        closing = address.find("]")
        if closing <= 1 or closing + 2 > len(address) or address[closing + 1] != ":":
            raise ValueError(f"Invalid bracketed IPv6 rank0_address {rank0_address!r}.")
        host = address[1:closing]
        port = address[closing + 2 :]
    else:
        host, sep, port = address.rpartition(":")
        if not sep or not host or ":" in host:
            raise ValueError(f"Invalid rank0_address {rank0_address!r}.")
    if any(ch.isspace() for ch in host):
        raise ValueError(
            f"Invalid host with whitespace in rank0_address {rank0_address!r}."
        )
    if not (port.isascii() and port.isdigit()):
        raise ValueError(f"Invalid port in rank0_address {rank0_address!r}.")
    port_int = int(port)
    if not (1 <= port_int <= 65535):
        raise ValueError(
            f"Port out of range (1..65535) in rank0_address {rank0_address!r}."
        )
    return host, port


def build_worker_rank_env_vars(
    *,
    mode: WorkerEnvMode | str,
    spmd_id: str,
    rank: int,
    world_size: int,
    local_rank: int,
    local_world_size: int,
    node_rank: int,
    num_nodes: int,
    rank0_address: str | None = None,
) -> dict[str, str]:
    """Build deterministic process-level rank environment variables for one worker."""
    resolved_mode = coerce_worker_env_mode(mode)
    if resolved_mode is WorkerEnvMode.NONE:
        return {}

    if not isinstance(spmd_id, str) or not spmd_id.strip():
        raise ValueError(f"spmd_id must be a non-empty str, got {spmd_id!r}.")
    for field_name, value in (
        ("rank", rank),
        ("local_rank", local_rank),
        ("node_rank", node_rank),
    ):
        if type(value) is not int or value < 0:
            raise ValueError(f"{field_name} must be a non-negative int, got {value!r}.")
    for field_name, value in (
        ("world_size", world_size),
        ("local_world_size", local_world_size),
        ("num_nodes", num_nodes),
    ):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{field_name} must be a positive int, got {value!r}.")
    if rank >= world_size:
        raise ValueError(f"rank ({rank}) must be < world_size ({world_size}).")
    if local_rank >= local_world_size:
        raise ValueError(
            f"local_rank ({local_rank}) must be < local_world_size ({local_world_size})."
        )
    if node_rank >= num_nodes:
        raise ValueError(f"node_rank ({node_rank}) must be < num_nodes ({num_nodes}).")
    if local_world_size > world_size:
        raise ValueError(
            f"local_world_size ({local_world_size}) must be <= world_size ({world_size})."
        )

    normalized_rank0_address: str | None = None
    if rank0_address is not None:
        host, port = split_rank0_host_port(rank0_address)
        normalized_rank0_address = rank0_address.strip()
    else:
        host = port = ""

    env_vars: dict[str, str] = {
        "FLUXWAY_SPMD_ID": spmd_id,
        "FLUXWAY_RANK": str(rank),
        "FLUXWAY_WORLD_SIZE": str(world_size),
        "FLUXWAY_LOCAL_RANK": str(local_rank),
        "FLUXWAY_LOCAL_WORLD_SIZE": str(local_world_size),
        "FLUXWAY_NODE_RANK": str(node_rank),
        "FLUXWAY_NUM_NODES": str(num_nodes),
    }
    if normalized_rank0_address is not None:
        env_vars["FLUXWAY_RANK0_ADDRESS"] = normalized_rank0_address

    if resolved_mode is WorkerEnvMode.TORCH_COMPAT:
        env_vars.update(
            {
                "RANK": str(rank),
                "WORLD_SIZE": str(world_size),
                "LOCAL_RANK": str(local_rank),
                "LOCAL_WORLD_SIZE": str(local_world_size),
                "GROUP_RANK": str(node_rank),
                "ROLE_RANK": str(rank),
            }
        )
        if normalized_rank0_address is not None:
            env_vars["MASTER_ADDR"] = host
            env_vars["MASTER_PORT"] = port

    return env_vars


def _extract_user_env_vars(runtime_env: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if not runtime_env:
        return {}
    raw_user_env = runtime_env.get("env_vars")
    if raw_user_env is None:
        return {}
    if not isinstance(raw_user_env, Mapping):
        raise TypeError("runtime_env.env_vars must be a mapping")
    return raw_user_env


def merge_worker_runtime_env(
    base_runtime_env: Mapping[str, Any] | None,
    generated_env_vars: Mapping[str, str],
) -> dict[str, Any]:
    """Merge generated rank env vars into a Ray ``runtime_env`` without overriding user keys."""
    merged = dict(base_runtime_env or {})
    if not generated_env_vars:
        return merged
    raw_user_env = _extract_user_env_vars(merged)
    merged["env_vars"] = {**generated_env_vars, **raw_user_env}
    return merged


def apply_worker_process_env_vars(
    generated_env_vars: Mapping[str, str],
    *,
    user_runtime_env: Mapping[str, Any] | None = None,
    environ: MutableMapping[str, str] | None = None,
) -> dict[str, str | None]:
    """Apply generated rank env vars to ``os.environ`` while respecting user overrides.

    Returns a snapshot of prior values (``None`` for newly added keys) that can
    be passed to :func:`restore_worker_process_env_vars` on worker teardown.
    """
    if not generated_env_vars:
        return {}
    target = os.environ if environ is None else environ
    explicit_user_keys = set(_extract_user_env_vars(user_runtime_env))
    previous: dict[str, str | None] = {}
    for key, value in generated_env_vars.items():
        if key in explicit_user_keys:
            continue
        previous[key] = target.get(key)
        target[key] = value
    return previous


def restore_worker_process_env_vars(
    previous_env_vars: Mapping[str, str | None],
    *,
    environ: MutableMapping[str, str] | None = None,
) -> None:
    """Restore environment variables previously overwritten by :func:`apply_worker_process_env_vars`."""
    if not previous_env_vars:
        return
    target = os.environ if environ is None else environ
    for key, prev_value in previous_env_vars.items():
        if prev_value is None:
            target.pop(key, None)
        else:
            target[key] = prev_value


__all__ = [
    "WorkerEnvMode",
    "apply_worker_process_env_vars",
    "build_worker_rank_env_vars",
    "coerce_worker_env_mode",
    "merge_worker_runtime_env",
    "restore_worker_process_env_vars",
    "split_rank0_host_port",
]
