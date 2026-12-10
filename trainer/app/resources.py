"""Pre-flight resource checks (cgroup v2/v1 aware)."""
import os
import shutil
from pathlib import Path


def _read_int(path):
    try:
        v = Path(path).read_text().strip()
        return None if v == "max" else int(v)
    except (OSError, ValueError):
        return None


def cgroup_mem_mb():
    """(limit_mb|None, used_mb|None) for this container."""
    lim = _read_int("/sys/fs/cgroup/memory.max") or _read_int("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    use = _read_int("/sys/fs/cgroup/memory.current") or _read_int("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    if lim is not None and lim > 1 << 50:
        lim = None
    return (lim / 1048576 if lim else None, use / 1048576 if use else None)


def meminfo_available_mb():
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024
    except (OSError, ValueError):
        pass
    return None


def free_memory_mb():
    lim, use = cgroup_mem_mb()
    cands = []
    if lim is not None and use is not None:
        cands.append(lim - use)
    avail = meminfo_available_mb()
    if avail is not None:
        cands.append(avail)
    return min(cands) if cands else None


def free_disk_mb(path):
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / 1048576


def proc_rss_mb(pid):
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except (OSError, ValueError):
        pass
    return None


def group_rss_mb(pgid):
    """Sum RSS (MB) of all processes in a process group (worker + dataloader workers)."""
    total = 0.0
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        try:
            stat = Path(f"/proc/{d}/stat").read_text()
            fields = stat[stat.rindex(")") + 2:].split()
            if int(fields[2]) == pgid:           # pgrp
                total += int(fields[21]) * (os.sysconf("SC_PAGE_SIZE") / 1048576)   # rss pages
        except (OSError, ValueError, IndexError):
            continue
    return total or None


def train_mem_estimate_mb(imgsz: int, batch: int, bench: dict | None = None) -> float:
    """Peak container memory estimate: measured (scaled) if a benchmark exists, else conservative formula."""
    rows = (bench or {}).get("rows") or []
    def peak(r):   # sampled cgroup peak can miss spikes: also use RSS of main + 2 dataloader workers
        return max(r.get("peak_cgroup_mb") or 0, (r.get("peak_rss_mb") or 0) + 2 * (r.get("peak_child_rss_mb") or 0))
    rows = [dict(r, peak_cgroup_mb=peak(r)) for r in rows if peak(r)]
    if rows:
        r = min(rows, key=lambda r: (abs(r["imgsz"] - imgsz) / 640 + abs(r["batch"] - batch) / 8))
        base = 700.0
        per = max(r["peak_cgroup_mb"] - base, 50.0) / max(r["batch"] * (r["imgsz"] / 640) ** 2, 0.1)
        return base + per * batch * (imgsz / 640) ** 2
    return 1500.0 + batch * (imgsz / 640) ** 2 * 250.0


def preflight(cfg, imgsz, batch, bench=None, force=False) -> dict:
    free = free_memory_mb()
    need = train_mem_estimate_mb(imgsz, batch, bench)
    disk = free_disk_mb(cfg.data)
    warnings, errors = [], []
    if disk < cfg.min_free_disk_mb:
        errors.append(f"Only {disk:.0f} MB free disk in /data (need >= {cfg.min_free_disk_mb} MB).")
    if free is not None:
        if need > free:
            msg = (f"Estimated training memory {need:.0f} MB exceeds free memory {free:.0f} MB. "
                   f"Lower batch size or image size, or stop other containers.")
            (warnings if force else errors).append(msg)
        elif need > 0.8 * free:
            warnings.append(f"Training needs ~{need:.0f} MB of {free:.0f} MB free memory: tight, other containers may be slowed.")
    return {"ok": not errors, "errors": errors, "warnings": warnings,
            "free_mem_mb": None if free is None else round(free), "est_need_mb": round(need),
            "free_disk_mb": round(disk), "measured": bool(bench and bench.get("rows"))}


def available_cpus() -> int:
    """CPUs this process may really use: min(affinity/cpuset, cgroup CPU quota). Never fails, never < 1.
    (A compose `cpus:` limit is a CFS quota, which os.cpu_count() does not see.)"""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    for path in ("/sys/fs/cgroup/cpu.max",):                  # cgroup v2: "<quota> <period>" or "max <period>"
        try:
            q, p = Path(path).read_text().split()[:2]
            if q != "max" and int(p) > 0:
                n = min(n, max(1, -(-int(q) // int(p))))
        except (OSError, ValueError):
            pass
    q, p = _read_int("/sys/fs/cgroup/cpu/cpu.cfs_quota_us"), _read_int("/sys/fs/cgroup/cpu/cpu.cfs_period_us")   # cgroup v1
    if q and q > 0 and p:
        n = min(n, max(1, -(-q // p)))
    return max(1, n)
