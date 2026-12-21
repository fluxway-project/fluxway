from __future__ import annotations

from dataclasses import dataclass, field
from math import prod

from fluxway.common.tensor.mesh import DeviceMesh
from fluxway.common.core.frozen_mapping import freeze_mapping


class ExecutionGroup:
    __slots__ = ("_physical_ranks", "_logical_mesh", "_logical_by_physical")

    def __init__(
        self,
        physical_ranks: tuple[int, ...],
        logical_mesh: DeviceMesh,
    ) -> None:
        if not isinstance(physical_ranks, tuple):
            raise TypeError("execution group physical_ranks must be a tuple")
        if not isinstance(logical_mesh, DeviceMesh):
            raise TypeError("execution group logical_mesh must be DeviceMesh")
        frozen_mesh = logical_mesh.frozen_copy()
        ranks = physical_ranks
        if len(ranks) != frozen_mesh.size or len(set(ranks)) != len(ranks):
            raise ValueError(
                "execution group must contain one physical rank per logical lane"
            )
        if any(type(rank) is not int or rank < 0 for rank in ranks):
            raise ValueError("execution group requires nonnegative integer ranks")
        if tuple(frozen_mesh.flatten()) != tuple(range(len(ranks))):
            raise ValueError("execution group mesh must use logical rank coordinates")

        self._physical_ranks = ranks
        self._logical_mesh = frozen_mesh
        self._logical_by_physical = freeze_mapping(
            {rank: i for i, rank in enumerate(ranks)}
        )

    @property
    def physical_ranks(self) -> tuple[int, ...]:
        return self._physical_ranks

    @property
    def logical_mesh(self) -> DeviceMesh:
        return self._logical_mesh

    @classmethod
    def create(
        cls, physical_ranks: tuple[int, ...], logical_mesh: DeviceMesh
    ) -> ExecutionGroup:
        return cls(physical_ranks, logical_mesh)

    def logical_rank(self, physical_rank: int) -> int:
        try:
            return self._logical_by_physical[physical_rank]
        except KeyError as error:
            raise ValueError(
                f"physical rank {physical_rank} is outside execution group"
            ) from error

    def physical_rank(self, logical_rank: int) -> int:
        if not 0 <= logical_rank < len(self._physical_ranks):
            raise ValueError(f"logical rank {logical_rank} is outside execution group")
        return self._physical_ranks[logical_rank]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExecutionGroup):
            return False
        return (
            self._physical_ranks == other._physical_ranks
            and self._logical_mesh == other._logical_mesh
        )

    def __hash__(self) -> int:
        return hash((self._physical_ranks, self._logical_mesh))

    def __repr__(self) -> str:
        return (
            f"ExecutionGroup(physical_ranks={self._physical_ranks!r}, "
            f"logical_mesh={self._logical_mesh!r})"
        )

    def __getstate__(self) -> tuple[tuple[int, ...], DeviceMesh]:
        return (self._physical_ranks, self._logical_mesh)

    def __setstate__(self, state: tuple[tuple[int, ...], DeviceMesh]) -> None:
        physical_ranks, logical_mesh = state
        self._physical_ranks = physical_ranks
        self._logical_mesh = logical_mesh
        self._logical_by_physical = freeze_mapping(
            {rank: i for i, rank in enumerate(physical_ranks)}
        )


@dataclass(frozen=True, slots=True)
class ExecutionLayout:
    groups: tuple[ExecutionGroup, ...]
    _group_by_rank: tuple[int, ...] = field(repr=False)
    cycle: tuple[tuple[int, ...], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.groups, tuple):
            raise TypeError("execution layout groups must be a tuple")
        if not isinstance(self._group_by_rank, tuple):
            raise TypeError("execution layout rank index must be a tuple")
        if not isinstance(self.cycle, tuple):
            raise TypeError("execution layout cycle must be a tuple")
        groups = self.groups
        if not groups:
            raise ValueError("execution layout requires groups")
        mesh = groups[0].logical_mesh
        if any(group.logical_mesh != mesh for group in groups):
            raise ValueError("execution groups must share a logical mesh")
        ranks = tuple(rank for group in groups for rank in group.physical_ranks)
        if sorted(ranks) != list(range(len(ranks))):
            raise ValueError("execution groups must cover physical ranks exactly once")
        if len(self._group_by_rank) != len(ranks):
            raise ValueError("execution layout rank index length mismatch")
        if self.cycle != tuple(group.physical_ranks for group in groups):
            raise ValueError("execution layout cycle does not match groups")

    @property
    def world_size(self) -> int:
        return len(self._group_by_rank)

    @property
    def logical_mesh(self) -> DeviceMesh:
        return self.groups[0].logical_mesh

    @property
    def is_interleaved(self) -> bool:
        return len(self.groups) > 1

    @property
    def unit_size(self) -> int:
        return self.groups[0].logical_mesh.size

    def _group_index(self, physical_rank: int) -> int:
        if not 0 <= physical_rank < self.world_size:
            raise ValueError(
                f"physical rank {physical_rank} is outside execution layout"
            )
        return self._group_by_rank[physical_rank]

    def group_for_rank(self, physical_rank: int) -> ExecutionGroup:
        return self.groups[self._group_index(physical_rank)]

    def active_steps_before(self, physical_rank: int, position: int) -> int:
        cycles, remainder = divmod(position, len(self.groups))
        return cycles + (self._group_index(physical_rank) < remainder)

    def group_for_step(self, step: int) -> ExecutionGroup:
        if type(step) is not int or step < 0:
            raise ValueError("execution step must be a nonnegative integer")
        return self.groups[step % len(self.groups)]

    def is_active(self, physical_rank: int, step: int) -> bool:
        return self.group_for_rank(physical_rank) is self.group_for_step(step)


def validate_step_cycle_active_rank_groups(
    groups: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    """Validate a step-cycle active rank grouping specification."""
    if not groups or any(not group for group in groups):
        raise ValueError("step_cycle_active_rank_groups must contain nonempty groups.")
    group_size = len(groups[0])
    if any(len(group) != group_size for group in groups):
        raise ValueError("step_cycle_active_rank_groups must have equal group sizes.")
    seen: set[int] = set()
    for group in groups:
        for rank in group:
            if type(rank) is not int or rank < 0:
                raise ValueError(
                    "step_cycle_active_rank_groups ranks must be non-negative ints."
                )
            if rank in seen:
                raise ValueError(
                    "step_cycle_active_rank_groups must not contain duplicate ranks."
                )
            seen.add(rank)
    return groups


def compile_execution_layout(
    mesh: DeviceMesh,
    *,
    groups: tuple[tuple[int, ...], ...] | None = None,
) -> ExecutionLayout:
    if groups is None:
        ranks: tuple[tuple[int, ...], ...] = (tuple(range(mesh.size)),)
    else:
        ranks = validate_step_cycle_active_rank_groups(groups)
    size = len(ranks[0])
    if mesh.size % size:
        raise ValueError(
            f"mesh size {mesh.size} must be divisible by execution group size {size}"
        )
    trailing = prod(mesh.shape[1:])
    if size % trailing:
        raise ValueError(
            f"execution group size {size} must be divisible by trailing mesh size {trailing}"
        )
    logical_mesh = DeviceMesh(mesh.axis_names, (size // trailing,) + mesh.shape[1:])
    canonical_groups = tuple(
        ExecutionGroup.create(tuple(group), logical_mesh) for group in ranks
    )
    flat_ranks = tuple(
        rank for group in canonical_groups for rank in group.physical_ranks
    )
    if sorted(flat_ranks) != list(range(mesh.size)):
        raise ValueError("execution groups must cover physical ranks exactly once")
    inverse = [0] * mesh.size
    for index, group in enumerate(canonical_groups):
        for rank in group.physical_ranks:
            inverse[rank] = index
    layout = ExecutionLayout(
        groups=canonical_groups,
        _group_by_rank=tuple(inverse),
        cycle=tuple(group.physical_ranks for group in canonical_groups),
    )
    if layout.world_size != mesh.size:
        raise ValueError("execution groups must cover the declared physical mesh")
    return layout


def _partition_group_count(world_size: int, group_size: int) -> int:
    if type(world_size) is not int or world_size <= 0:
        raise ValueError("world_size must be a positive integer.")
    if type(group_size) is not int or group_size <= 0:
        raise ValueError("group_size must be a positive integer.")
    if world_size % group_size:
        raise ValueError(
            f"world_size {world_size} must be divisible by group_size {group_size}."
        )
    return world_size // group_size


def contiguous_step_cycle_groups(
    world_size: int, group_size: int
) -> tuple[tuple[int, ...], ...]:
    """Partition ``world_size`` ranks into contiguous step-cycle active groups of ``group_size``."""
    _partition_group_count(world_size, group_size)
    return tuple(
        tuple(range(start, start + group_size))
        for start in range(0, world_size, group_size)
    )


def strided_step_cycle_groups(
    world_size: int, group_size: int
) -> tuple[tuple[int, ...], ...]:
    """Partition ``world_size`` ranks into strided step-cycle active groups of ``group_size``."""
    num_groups = _partition_group_count(world_size, group_size)
    return tuple(
        tuple(slot + lane * num_groups for lane in range(group_size))
        for slot in range(num_groups)
    )
