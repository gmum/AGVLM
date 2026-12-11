"""Runtime memory instrumentation for debugging OOMs in distributed jobs."""

from __future__ import annotations

from pathlib import Path

import torch

__all__ = [
    "cgroup_memory",
    "cgroup_peak",
    "gpu_summary",
    "proc_rss_mb",
    "report",
]

_GIB = 2**30


def proc_rss_mb() -> int:
    """Current process RSS in MiB, from ``/proc/self/status``; 0 if unreadable."""
    try:
        with open("/proc/self/status") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 0


def _cgroup_dir() -> Path | None:
    """The enclosing cgroup v2 directory, or ``None`` if it cannot be resolved."""
    try:
        relative = ""
        with open("/proc/self/cgroup") as handle:
            for line in handle:
                parts = line.strip().split(":")
                if len(parts) == 3 and parts[0] == "0":
                    relative = parts[2]
        return Path("/sys/fs/cgroup") / relative.lstrip("/") if relative else None
    except OSError:
        return None


def cgroup_memory() -> tuple[int, int]:
    """``(current, limit)`` bytes of the enclosing cgroup v2, or ``(0, 0)``."""
    base = _cgroup_dir()
    if base is None:
        return (0, 0)
    try:
        current = int((base / "memory.current").read_text().strip())
        raw_limit = (base / "memory.max").read_text().strip()
        limit = 0 if raw_limit == "max" else int(raw_limit)
        return (current, limit)
    except (OSError, ValueError):
        return (0, 0)


def cgroup_peak() -> int:
    """High-water mark of the enclosing cgroup in bytes, or 0 if unreadable."""
    base = _cgroup_dir()
    if base is None:
        return 0
    try:
        return int((base / "memory.peak").read_text().strip())
    except (OSError, ValueError):
        return 0


def gpu_summary() -> str:
    """One-line per-device GPU memory summary for this process."""
    if not torch.cuda.is_available():
        return "gpu: n/a"
    parts = []
    for index in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(index)
        parts.append(
            f"gpu{index}: "
            f"alloc={torch.cuda.memory_allocated(index) / _GIB:.1f}G "
            f"resv={torch.cuda.memory_reserved(index) / _GIB:.1f}G "
            f"peak={torch.cuda.max_memory_allocated(index) / _GIB:.1f}G "
            f"free={free / _GIB:.1f}G/{total / _GIB:.1f}G"
        )
    return " | ".join(parts)


def report(tag: str, rank: int = -1) -> str:
    """One-line memory report: cgroup current/peak/limit, RSS, GPU."""
    current, limit = cgroup_memory()
    peak = cgroup_peak()
    bits = []
    if limit:
        bits.append(
            f"cgroup={current / _GIB:.2f}/{limit / _GIB:.1f}G "
            f"({max(0, limit - current) / _GIB:.2f}G left)"
        )
    else:
        bits.append(f"cgroup={current / _GIB:.2f}G (no limit)")
    bits.append(f"peak={peak / _GIB:.2f}G" if peak else "peak=?")
    bits.append(f"rss={proc_rss_mb()}M")
    bits.append(gpu_summary())
    prefix = f"rank {rank} " if rank >= 0 else ""
    return f"[MEM:{tag}] {prefix}{' ; '.join(bits)}"
