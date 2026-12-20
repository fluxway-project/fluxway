"""Transport Planner — pure routing math over a `RoutingDomain`.

The planner is L2 in the four-layer communication stack. It consumes a
`RoutingDomain` (a Cartesian product of independent `RoutingAxis` objects
plus a `DeviceMesh` and an optional `ReplicaSpec`) and emits a flat 1-D
`TransportPlan`.

Design invariants
-----------------
1. Tensor data shape is *invisible* to the planner. The single input is the
   `RoutingDomain`, which carries only routing-domain sizes — never `(N, D)`
   data shape. Historical `routing_global_shape` / `dst_partitions` /
   `dst_routing_dim` parameters are intentionally absent so the
   `sort_indices.len = N × D` broadcast leak cannot be reintroduced.
2. `sort_indices` is always 1-D of length `domain.domain_size`. Cartesian
   broadcasting only ever happens *between routing axes*, not into tensor
   data dims.
3. Backend neutrality: only generic `backend.*` ops are used (where, argsort,
   bincount, cumsum, unravel_index, coordinate_to_device, cast, zeros, ones,
   reshape). Hybrid / Jax / Torch backends are interchangeable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import logging

import numpy as np

from fluxway.common.tensor.backend import get_backend, infer_common_device
from fluxway.common.tensor.dtype import DTypeRegistry
from fluxway.common.tensor.sharding import (
    ConstantIndices,
    IndicesSpec,
    LiteralIndices,
    RoutingDomain,
    RoutingParadigm,
)

logger = logging.getLogger(__name__)


# ============================================================
# TransportPlan — Result of compute_plan(domain)
# ============================================================


@dataclass(frozen=True, slots=True)
class DestinationAssignment:
    ranks: Any
    entity_count: int
    target_rank_count: int

    def __post_init__(self) -> None:
        if type(self.entity_count) is not int or self.entity_count < 0:
            raise ValueError(
                "Destination assignment entity count must be a non-negative int."
            )
        if type(self.target_rank_count) is not int:
            raise TypeError("Destination assignment target rank count must be an int.")
        if self.target_rank_count <= 0:
            raise ValueError(
                "Destination assignment target rank count must be positive."
            )


@dataclass
class TransportPlan:
    """Pure tensor description of a transport schedule.

    Attributes:
        sort_indices: 1-D permutation of length `domain.domain_size`,
            grouping rows by destination device.
        target_devices: Tensor of destination device IDs, shape
            `(domain.domain_size,)` for non-replicated plans, or
            `(domain.domain_size, replica_size)` when `replica_size > 1`.
        send_counts: 1-D int32 tensor of length `target_num_workers`.
        target_num_workers: Total mesh size (= product over mesh.shape).
        replication_factor: `domain.replica_size`, ≥ 1.
    """

    sort_indices: Any
    target_devices: Any
    send_counts: Any
    target_num_workers: int
    replication_factor: int = 1
    invalid_destination_count: Any | None = None

    def iter_device_slices(self):
        """Iterate by device: yield (device_id, offset, count)."""
        backend = get_backend()
        counts = backend.to_numpy(self.send_counts)
        offset = 0
        for device_id in range(self.target_num_workers):
            count = int(counts[device_id])
            yield device_id, offset, count
            offset += count


# ============================================================
# TransportPlanner — single-entry routing math
# ============================================================


class TransportPlanner:
    """Computes a 1-D TransportPlan from a `RoutingDomain`.

    The public surface is the single static `compute_plan(src_local_rank,
    domain)` method. There is no longer a separate `plan(...)` entry —
    callers must construct a `RoutingDomain` (typically via
    `RoutingDomain.from_layout(...)`) before invoking the planner.
    """

    @staticmethod
    def compute_plan(
        src_local_rank: int,
        domain: RoutingDomain,
        *,
        target_device: str | None = None,
    ) -> TransportPlan:
        """Compute the transport plan for `src_local_rank` over `domain`.

        Args:
            src_local_rank: Logical rank of the calling worker in the
                source layout. Used only for diagnostics; the routing math
                is content-driven via `domain.axes[*].indices`.
            domain: Pure routing space — independent of any tensor data
                shape. Carries one `RoutingAxis` per routed mesh group,
                plus an optional `ReplicaSpec`.
            target_device: Optional device override for symbolic index
                allocations so routing plans stay co-located with GPU payloads.

        Returns:
            A `TransportPlan` whose `sort_indices` length equals
            `domain.domain_size`.
        """
        (
            sort_indices,
            target_devices,
            send_counts,
            target_num_workers,
            replica_size,
            invalid_destination_count,
        ) = TransportPlanner._compute_plan_internal(
            domain, src_local_rank, target_device=target_device
        )

        return TransportPlan(
            sort_indices=sort_indices,
            target_devices=target_devices,
            send_counts=send_counts,
            target_num_workers=target_num_workers,
            replication_factor=replica_size,
            invalid_destination_count=invalid_destination_count,
        )

    @staticmethod
    def compute_destination_assignment(
        assignment: DestinationAssignment,
    ) -> TransportPlan:
        ranks = assignment.ranks
        entity_count = assignment.entity_count
        target_rank_count = assignment.target_rank_count
        if isinstance(ranks, bool):
            raise TypeError("Destination assignment ranks cannot be bool.")
        if isinstance(ranks, int | np.integer):
            target_rank = int(ranks)
            if not 0 <= target_rank < target_rank_count:
                raise ValueError(
                    "Constant destination rank is outside the target domain: "
                    f"rank={target_rank} target_rank_count={target_rank_count}."
                )
            counts = np.zeros((target_rank_count,), dtype=np.int32)
            counts[target_rank] = entity_count
            return TransportPlan(
                sort_indices=None,
                target_devices=np.asarray([[target_rank]], dtype=np.int32),
                send_counts=counts,
                target_num_workers=target_rank_count,
                invalid_destination_count=np.int32(0),
            )
        if isinstance(ranks, np.ndarray):
            return _compute_numpy_destination_assignment(assignment)

        backend = get_backend()
        if not DTypeRegistry.resolve(backend.dtype(ranks)).is_integer:
            raise TypeError(
                f"Destination assignment ranks require an integer dtype, got {backend.dtype(ranks)}."
            )
        rank_device = backend.staging_device(ranks) or backend.device_of(ranks)
        shape = backend.shape(ranks)
        if len(shape) == 0:
            rank_axis = backend.arange(
                0,
                target_rank_count,
                dtype=backend.int32(),
                device=rank_device,
            )
            is_target = (ranks >= 0) * (ranks < target_rank_count)
            send_counts = (
                backend.cast(
                    rank_axis == ranks,
                    backend.int32(),
                )
                * entity_count
            )
            return TransportPlan(
                sort_indices=None,
                target_devices=backend.reshape(ranks, (1, 1)),
                send_counts=send_counts,
                target_num_workers=target_rank_count,
                invalid_destination_count=backend.cast(
                    is_target == 0,
                    backend.int32(),
                ),
            )
        if len(shape) != 1:
            raise ValueError(
                f"Destination assignment must be scalar or 1D, got shape={shape}."
            )
        capacity = shape[0]
        if entity_count > capacity:
            raise ValueError(
                f"Destination assignment entity_count={entity_count} exceeds "
                f"rank vector length={capacity}."
            )
        positions = backend.arange(
            0,
            capacity,
            dtype=backend.int32(),
            device=rank_device,
        )
        is_entity = positions < entity_count
        is_target = (ranks >= 0) * (ranks < target_rank_count)
        is_sentinel = ranks == target_rank_count
        is_protocol_value = backend.where(
            is_entity,
            (is_target + is_sentinel) > 0,
            is_sentinel,
        )
        invalid_destination_count = backend.sum(
            backend.cast(is_protocol_value == 0, backend.int32())
        )
        is_valid_target = is_entity & is_target
        safe_ranks = backend.where(is_valid_target, ranks, target_rank_count)
        sort_indices = backend.argsort(safe_ranks, dim=0, stable=True)
        count_indices = backend.where(is_valid_target, ranks, 0)
        send_counts = backend.bincount(
            count_indices,
            weights=backend.cast(is_valid_target, backend.int32()),
            minlength=target_rank_count,
        )
        return TransportPlan(
            sort_indices=sort_indices,
            target_devices=backend.reshape(safe_ranks, (-1, 1)),
            send_counts=backend.cast(send_counts, backend.int32()),
            target_num_workers=target_rank_count,
            invalid_destination_count=invalid_destination_count,
        )

    @staticmethod
    def _compute_plan_internal(
        domain: RoutingDomain,
        src_local_rank: int,
        *,
        target_device: str | None = None,
    ) -> tuple[Any, Any, Any, int, int, Any | None]:
        """JIT-friendly core. See `compute_plan` for the contract.

        The body never touches tensor data shape: every working tensor has
        shape `(N,)` (single-axis case) or broadcast-shape
        `(s_0, s_1, ..., s_{k-1})` then ravelled to `(N,)`, where
        `N = ∏ axis.size` and `s_i = axis_i.size`. No tensor data dimension
        ever participates.
        """
        backend = get_backend()

        mesh = domain.mesh
        mesh_names = tuple(mesh.axis_names)
        dst_num_workers = mesh.size
        num_axes = len(domain.axes)

        if num_axes == 0:
            raise ValueError(
                "RoutingDomain must have at least one RoutingAxis (full "
                "replication should be handled before reaching the planner)"
            )

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "[Planner] src_local_rank=%d domain_size=%d num_axes=%d "
                "replica_size=%d mesh_shape=%s",
                src_local_rank,
                domain.domain_size,
                num_axes,
                domain.replica_size,
                mesh.shape,
            )

        mesh_coords: list[Any | None] = [None] * len(mesh.shape)
        valid_axis_tensors: list[Any] = []
        invalid_coordinate_count: Any | None = None
        # Effective length per axis (== sort_indices length contribution).
        # Equals `axis.indices.length`, which is decoupled from `axis.size`
        # (the strategy `dim_size` — routing-domain GLOBAL extent).
        effective_lengths: list[int] = []

        # ---------- per-axis: indices → ranks → mesh coords ----------
        # Patch L: ``domain.combine`` selects between two semantics.
        #   - "cartesian" (default): every axis_pos's rank tensor is
        #     reshape-broadcast into its own dimension so the final
        #     ``primary_dest`` shape is ``∏ effective_lengths`` — the
        #     general routing-engine semantics retained for non-row-binding
        #     callers and existing planner unit tests.
        #   - "zip": all axes are zipped element-wise; the final shape is
        #     ``primary axis length``.  Required by L1 transport's
        #     ``backend.take(data, sort_indices, axes=(0,))`` row-binding,
        #     so ``sort_indices.len == row count`` and never the inflated
        #     Cartesian product.  ConstantIndices retentions a ``(1,)`` rank
        #     tensor and broadcasts via ``coordinate_to_device`` — zero
        #     materialisation cost for the constant axis.
        zip_mode = domain.combine == "zip"
        literal_tensors = [
            axis.indices.values
            for axis in domain.axes
            if isinstance(axis.indices, LiteralIndices)
        ]
        inferred_literal_dev = (
            infer_common_device(literal_tensors, backend) if literal_tensors else "cpu"
        )
        if (
            target_device is not None
            and target_device != "cpu"
            and inferred_literal_dev != "cpu"
            and target_device != inferred_literal_dev
        ):
            raise ValueError(
                f"Conflicting planner devices: literal_indices={inferred_literal_dev!r} "
                f"vs target_device={target_device!r}."
            )
        plan_device = (
            inferred_literal_dev
            if inferred_literal_dev != "cpu"
            else (target_device or "cpu")
        )

        for axis_pos, axis in enumerate(domain.axes):
            spec = axis.indices
            if not isinstance(spec, IndicesSpec):
                raise TypeError(
                    f"RoutingAxis.indices must be IndicesSpec; got "
                    f"{type(spec).__name__} on axis {axis_pos}"
                )
            if isinstance(spec, ConstantIndices) and spec.length < 0:
                raise ValueError(
                    f"ConstantIndices on axis {axis_pos} has placeholder "
                    f"length=-1; ``_build_routing_domain`` must finalise "
                    f"the length before reaching the planner."
                )
            eff_len = spec.length
            effective_lengths.append(eff_len)

            is_constant = isinstance(spec, ConstantIndices)
            if is_constant and not zip_mode:
                raise ValueError(
                    "ConstantIndices is only supported when RoutingDomain.combine='zip'. "
                    "Cartesian mode would require materializing a repeated constant axis."
                )

            # ConstantIndices fast path (zip-mode only): the rank tensor is
            # a single scalar broadcast to the primary axis length
            # downstream.  We never materialise a length-sized constant
            # array.  Cartesian mode falls through to the slow path so the
            # axis still inflates ``primary_dest`` correctly.
            if is_constant and zip_mode:
                if not isinstance(spec, ConstantIndices):
                    raise TypeError(
                        f"Expected ConstantIndices, got {type(spec).__name__}."
                    )
                if eff_len == 0:
                    ranks_axis = backend.zeros(
                        (0,), dtype=backend.int32(), device=plan_device
                    )
                    valid_axis = backend.zeros(
                        (0,), dtype=backend.int32(), device=plan_device
                    )
                else:
                    if isinstance(spec.value, bool) or not isinstance(
                        spec.value, int | np.integer
                    ):
                        raise TypeError(
                            f"ConstantIndices.value must be an integer, got {type(spec.value).__name__}."
                        )
                    const_val = spec.value
                    i64_info = np.iinfo(np.int64)
                    if const_val < i64_info.min or const_val > i64_info.max:
                        raise OverflowError(
                            f"ConstantIndices.value={const_val} exceeds 64-bit signed integer range."
                        )
                    needs_i64 = abs(const_val) > 0x7FFF_FFFF or axis.size > 0x7FFF_FFFF
                    const_dtype = (
                        backend.resolve_dtype("int64") if needs_i64 else backend.int32()
                    )
                    safe = backend.tensor(
                        [const_val], dtype=const_dtype, device=plan_device
                    )
                    if spec.valid_length is not None and spec.valid_length == 0:
                        valid_axis = backend.zeros(
                            (1,), dtype=backend.int32(), device=plan_device
                        )
                    else:
                        valid_axis = backend.ones(
                            (1,), dtype=backend.int32(), device=plan_device
                        )
                    if axis.strategy.routing_paradigm is RoutingParadigm.STATIC:
                        in_bounds = (safe >= 0) & (safe < axis.size)
                        is_valid = valid_axis > 0
                        axis_invalid = backend.sum(
                            backend.cast(is_valid & (~in_bounds), backend.int32())
                        )
                        invalid_coordinate_count = (
                            axis_invalid
                            if invalid_coordinate_count is None
                            else invalid_coordinate_count + axis_invalid
                        )
                        safe = backend.where(is_valid & in_bounds, safe, 0)
                    ranks_axis = axis.strategy(
                        safe,
                        dim_size=axis.size,
                        num_workers=axis.num_workers,
                        index_desc=axis.index_descriptor,
                    )
            elif eff_len == 0:
                # Empty axis — short-circuit to avoid arange(0) edge cases.
                ranks_axis = backend.zeros(
                    (0,), dtype=backend.int32(), device=plan_device
                )
                valid_axis = backend.zeros(
                    (0,), dtype=backend.int32(), device=plan_device
                )
            else:
                ranks_axis, valid_axis, axis_invalid = axis.strategy.plan_indices_spec(
                    spec,
                    dim_size=axis.size,
                    num_workers=axis.num_workers,
                    index_desc=axis.index_descriptor,
                    device=plan_device,
                )
                if axis_invalid is not None:
                    invalid_coordinate_count = (
                        axis_invalid
                        if invalid_coordinate_count is None
                        else invalid_coordinate_count + axis_invalid
                    )

            # Combine semantics:
            #   - cartesian: reshape this axis's rank/valid tensors into
            #     their own broadcast dimension so the final shape is
            #     ``∏ effective_lengths`` after coordinate_to_device.
            #   - zip: retention 1-D shapes; constant axes carry shape (1,) and
            #     non-constant axes must already share the same length
            #     (validated below).  XLA broadcast at
            #     ``coordinate_to_device`` time aligns shapes element-wise.
            if not zip_mode and num_axes > 1:
                bcast_shape = [1] * num_axes
                bcast_shape[axis_pos] = -1
                ranks_axis = backend.reshape(ranks_axis, tuple(bcast_shape))
                valid_axis = backend.reshape(valid_axis, tuple(bcast_shape))

            sub_idx = [mesh_names.index(name) for name in axis.mesh_axes]
            sub_shape = tuple(mesh.shape[i] for i in sub_idx)
            unraveled = backend.unravel_index(ranks_axis, sub_shape)
            if not isinstance(unraveled, tuple):
                unraveled = (unraveled,)
            for mesh_pos, coord in zip(sub_idx, unraveled, strict=True):
                mesh_coords[mesh_pos] = coord

            valid_axis_tensors.append(valid_axis)

        # Zip-mode invariant: all non-constant axes must share the same
        # entity count.  Detect mismatch early so callers can fix the
        # IndicesSpec rather than silently truncating via broadcast.
        if zip_mode:
            non_const_lens = [
                domain.axes[i].indices.length
                for i in range(num_axes)
                if not isinstance(domain.axes[i].indices, ConstantIndices)
            ]
            if len(set(non_const_lens)) > 1:
                raise ValueError(
                    f"RoutingDomain(combine='zip') requires all non-constant "
                    f"axes to share length; got {non_const_lens}.  Multi-axis "
                    f"routing under heterogeneous chunk geometry must be "
                    f"split at the call-site — see ``_build_routing_domain``."
                )

        # Combine valid masks across axes (Cartesian AND).
        combined_valid = valid_axis_tensors[0]
        for v in valid_axis_tensors[1:]:
            combined_valid = combined_valid * v

        coord_device = infer_common_device(mesh_coords, backend, default=plan_device)

        # Fill mesh axes that are neither routed nor replica-bound with 0.
        # Replica axes (if any) get rewritten by the replication step below.
        replica_axes = tuple(domain.replica.axes) if domain.replica is not None else ()
        filled_coords: list[Any] = [
            c
            if c is not None
            else backend.zeros((1,), dtype=backend.int32(), device=coord_device)
            for c in mesh_coords
        ]

        # ---------- replication: Cartesian product with replica axes ----------
        num_replicas = domain.replica_size

        if replica_axes:
            logical_flat = filled_coords[0]
            for dim_idx in range(1, len(filled_coords)):
                logical_flat = (
                    logical_flat * mesh.shape[dim_idx] + filled_coords[dim_idx]
                )
            primary_coords = backend.unravel_index(logical_flat, mesh.shape)
            if not isinstance(primary_coords, tuple):
                primary_coords = (primary_coords,)
            expanded_coords = [backend.reshape(c, (-1, 1)) for c in primary_coords]

            rep_axis_idx = [mesh.axis_map[ax] for ax in replica_axes]
            rep_shape = [mesh.shape[idx] for idx in rep_axis_idx]

            rep_flat_indices = backend.arange(
                0, num_replicas, dtype=backend.int32(), device=coord_device
            )

            if len(replica_axes) == 1:
                expanded_coords[rep_axis_idx[0]] = backend.reshape(
                    rep_flat_indices, (1, num_replicas)
                )
            else:
                rep_unraveled = backend.unravel_index(
                    rep_flat_indices, tuple(rep_shape)
                )
                if not isinstance(rep_unraveled, tuple):
                    rep_unraveled = (rep_unraveled,)
                for ax_id, r_coord in zip(rep_axis_idx, rep_unraveled, strict=True):
                    expanded_coords[ax_id] = backend.reshape(r_coord, (1, num_replicas))

            target_devices = mesh.coordinate_to_device(tuple(expanded_coords))
        else:
            primary_dest = mesh.coordinate_to_device(tuple(filled_coords))
            target_devices = backend.reshape(primary_dest, (-1, 1))

        # ---------- sort by destination device ----------
        primary_dest_flat = (
            backend.reshape(target_devices, (-1,))
            if num_replicas == 1
            else backend.reshape(backend.select(target_devices, dim=1, index=0), (-1,))
        )

        valid_mask_flat = backend.reshape(combined_valid, (-1,))

        # Sentinel rows (valid_mask == 0) are routed to a synthetic
        # `dst_num_workers` bucket so they sort to the very end and never
        # corrupt the per-device offsets used downstream.
        primary_dest_flat_for_sort = backend.where(
            valid_mask_flat > 0, primary_dest_flat, dst_num_workers
        )
        sort_indices = backend.argsort(primary_dest_flat_for_sort, dim=0, stable=True)

        # ---------- send counts (sentinels excluded via weights) ----------
        safe_primary_dest = backend.where(valid_mask_flat > 0, primary_dest_flat, 0)
        send_counts = backend.bincount(
            safe_primary_dest,
            weights=backend.cast(valid_mask_flat, backend.int32()),
            minlength=dst_num_workers,
        )
        send_counts = backend.cast(send_counts, backend.int32())

        return (
            sort_indices,
            target_devices,
            send_counts,
            dst_num_workers,
            num_replicas,
            invalid_coordinate_count,
        )


# ============================================================
# Internal helpers
# ============================================================


def _compute_numpy_destination_assignment(
    assignment: DestinationAssignment,
) -> TransportPlan:
    ranks = assignment.ranks
    entity_count = assignment.entity_count
    target_rank_count = assignment.target_rank_count
    if not np.issubdtype(ranks.dtype, np.integer):
        raise TypeError(
            f"Destination ranks must use an integer dtype, got {ranks.dtype}."
        )
    if ranks.ndim == 0:
        return TransportPlanner.compute_destination_assignment(
            DestinationAssignment(
                ranks=int(ranks),
                entity_count=entity_count,
                target_rank_count=target_rank_count,
            )
        )
    if ranks.ndim != 1:
        raise ValueError(
            f"Destination assignment must be scalar or 1D, got shape={ranks.shape}."
        )
    capacity = int(ranks.shape[0])
    if entity_count > capacity:
        raise ValueError(
            f"Destination assignment entity_count={entity_count} exceeds "
            f"rank vector length={capacity}."
        )
    entity_ranks = ranks[:entity_count]
    padding_ranks = ranks[entity_count:]
    invalid_entities = np.flatnonzero(
        (entity_ranks < 0) | (entity_ranks > target_rank_count)
    )
    invalid_padding = np.flatnonzero(padding_ranks != target_rank_count)
    if invalid_entities.size or invalid_padding.size:
        raise ValueError(
            "Destination assignment must contain target ranks in its entity region "
            f"and sentinel {target_rank_count} in its padding region: "
            f"invalid_entity_offsets={invalid_entities.tolist()} "
            f"invalid_padding_offsets={invalid_padding.tolist()}."
        )
    send_counts = np.bincount(
        entity_ranks[entity_ranks < target_rank_count],
        minlength=target_rank_count,
    ).astype(np.int32, copy=False)
    already_grouped = ranks.size < 2 or bool(np.all(ranks[1:] >= ranks[:-1]))
    sort_indices = None if already_grouped else np.argsort(ranks, kind="stable")
    return TransportPlan(
        sort_indices=sort_indices,
        target_devices=ranks.reshape(-1, 1),
        send_counts=send_counts,
        target_num_workers=target_rank_count,
        invalid_destination_count=np.int32(0),
    )
