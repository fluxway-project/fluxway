"""Zero-subprocess, non-synchronizing process and framework allocator resource collector."""

from __future__ import annotations

import gc
import os
import resource
import sys
from typing import Any

from fluxway.monitoring.schema import DeviceMemoryStats, ProcessResourceStats


def _read_rss_bytes() -> int:
    if sys.platform.startswith("linux"):
        with open("/proc/self/statm", encoding="ascii") as fh:
            parts = fh.read().split()
        if len(parts) >= 2:
            return int(parts[1]) * os.sysconf("SC_PAGE_SIZE")
    usage = resource.getrusage(resource.RUSAGE_SELF)
    if sys.platform == "darwin":
        return usage.ru_maxrss
    return usage.ru_maxrss * 1024


def _read_open_fds() -> int:
    if sys.platform.startswith("linux"):
        return len(os.listdir("/proc/self/fd"))
    if sys.platform == "darwin":
        return len(os.listdir("/dev/fd"))
    return 0


def collect_process_resources(backend: Any | None = None) -> ProcessResourceStats:
    """Collect process RSS/FD/GC and optional framework allocator stats without GPU sync."""
    device_memory: DeviceMemoryStats | None = None
    if backend is not None:
        memory_stats_fn = getattr(backend, "memory_stats", None)
        if callable(memory_stats_fn):
            stats = memory_stats_fn()
            if isinstance(stats, DeviceMemoryStats):
                device_memory = stats
    gc_counts = gc.get_count()
    return ProcessResourceStats(
        rss_bytes=_read_rss_bytes(),
        open_fds=_read_open_fds(),
        gc_collections=(gc_counts[0], gc_counts[1], gc_counts[2]),
        device_memory=device_memory,
    )
