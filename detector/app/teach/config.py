"""Teaching configuration (derived from the detector Settings or, in subprocesses, from the environment)."""
import os
from dataclasses import dataclass
from pathlib import Path


def default_threads() -> int:
    from .resources import available_cpus
    return available_cpus()


@dataclass
class TeachConfig:
    data: Path = Path("/data/teach")          # TEACH_DATA: objects/, jobs/, .outbox/, sent.json (detector's own volume)
    weights: Path = Path("/weights")          # WEIGHTS_DIR: sam2.1_t.pt (+ optional mobile_sam.pt), baked into the image
    threads: int = 4                          # TEACH_THREADS: torch threads of the select/propagate jobs
    sam_idle_s: float = 300.0                 # SAM_IDLE_S: release the interactive SAM worker after this idle time
    kill_grace_s: float = 5.0
    update_url: str = ""                      # UPDATE_SERVER_URL (Send needs it; empty = teaching off)
    client_key: str = ""                      # UPDATE_CLIENT_KEY
    max_submission_mb: int = 500              # TEACH_MAX_SUBMISSION_MB: largest submission package
    send_timeout_s: float = 600.0
    enabled: bool = True                      # DETECTOR_TEACH (default 1); also needs update_url

    @classmethod
    def from_env(cls) -> "TeachConfig":
        e = os.environ
        base = Path(e.get("DETECTOR_DATA", "/data"))
        return cls(data=Path(e.get("TEACH_DATA") or base / "teach"), weights=Path(e.get("WEIGHTS_DIR", "/weights")),
                   threads=threads_from(e.get("TEACH_THREADS") or e.get("TORCH_THREADS")),
                   sam_idle_s=float(e.get("SAM_IDLE_S") or 300),
                   update_url=(e.get("UPDATE_SERVER_URL") or "").strip().rstrip("/"),
                   client_key=(e.get("UPDATE_CLIENT_KEY") or "").strip(),
                   max_submission_mb=int(e.get("TEACH_MAX_SUBMISSION_MB") or 500),
                   enabled=(e.get("DETECTOR_TEACH", "1").strip().lower() not in ("0", "false", "no", "off")))

    @property
    def objects(self) -> Path: return self.data / "objects"
    @property
    def jobs(self) -> Path: return self.data / "jobs"
    @property
    def outbox(self) -> Path: return self.data / ".outbox"
    @property
    def sent(self) -> Path: return self.data / "sent.json"

    def can_send(self) -> bool:
        return bool(self.enabled and self.update_url and self.client_key)

    def ensure(self) -> None:
        for p in (self.objects, self.jobs):
            p.mkdir(parents=True, exist_ok=True)


def threads_from(value) -> int:
    n = default_threads()
    try:
        v = int(value) if value not in (None, "") else n
    except ValueError:
        v = n
    return max(1, min(v, n))
