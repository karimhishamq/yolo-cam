"""Small resource helpers (Linux /proc + cgroup aware; harmless fallbacks elsewhere)."""
import os
import shutil
from pathlib import Path


def available_cpus() -> int:
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    try:
        q, p = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        if q != "max" and int(p) > 0:
            n = min(n, max(1, -(-int(q) // int(p))))
    except (OSError, ValueError):
        pass
    return max(1, n)


def free_disk_mb(path) -> float:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / 1048576


def group_rss_mb(pgid):
    """Sum RSS (MB) of all processes in a process group (Linux only; None elsewhere)."""
    if not os.path.isdir("/proc"):
        return None
    total = 0.0
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            stat = Path(f"/proc/{d}/stat").read_text()
            fields = stat[stat.rindex(")") + 2:].split()
            if int(fields[2]) == pgid:
                total += int(fields[21]) * (os.sysconf("SC_PAGE_SIZE") / 1048576)
        except (OSError, ValueError, IndexError):
            continue
    return total or None
