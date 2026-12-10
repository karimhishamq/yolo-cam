"""Runtime configuration (env driven, resolved at call time so tests can override)."""
import os
from dataclasses import dataclass
from pathlib import Path


def _threads(value) -> int:
    """TORCH_THREADS if set and sane, capped to the CPUs really available; default = all available CPUs.
    Never fails: a machine with fewer cores than the old fixed 6 just uses what it has."""
    from .resources import available_cpus
    n = available_cpus()
    try:
        v = int(value) if value not in (None, "") else n
    except ValueError:
        v = n
    return max(1, min(v, n))


@dataclass
class Config:
    data: Path = Path("/data")
    weights: Path = Path("/weights")
    threads: int = 6
    keep_models: int = 5
    min_free_disk_mb: int = 1500
    kill_grace_s: float = 5.0
    sam_idle_s: float = 300.0

    @classmethod
    def from_env(cls) -> "Config":
        e = os.environ
        return cls(
            data=Path(e.get("DATA_DIR", "/data")),
            weights=Path(e.get("WEIGHTS_DIR", "/weights")),
            threads=_threads(e.get("TORCH_THREADS")),
            keep_models=int(e.get("KEEP_MODELS", "5")),
            min_free_disk_mb=int(e.get("MIN_FREE_DISK_MB", "1500")),
            sam_idle_s=float(e.get("SAM_IDLE_S", "300")),
        )

    @property
    def jobs(self) -> Path: return self.data / "jobs"
    @property
    def models(self) -> Path: return self.data / "models"
    @property
    def datasets(self) -> Path: return self.data / "datasets"
    @property
    def objects(self) -> Path: return self.data / "objects"
    @property
    def benchmark(self) -> Path: return self.data / "benchmark.json"

    def ensure(self) -> None:
        for p in (self.jobs, self.models, self.datasets, self.objects):
            p.mkdir(parents=True, exist_ok=True)
