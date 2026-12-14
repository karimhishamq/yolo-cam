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


def _image_base():
    """TRAINER_BASE (env, set by the launcher) or /app/launcher/BASE; None outside the image / without the launcher."""
    try:
        from launcher.base import image_base
    except ImportError:
        return None
    return image_base("trainer")


@dataclass
class Config:
    data: Path = Path("/data")
    weights: Path = Path("/weights")
    threads: int = 6
    keep_models: int = 5
    min_free_disk_mb: int = 1500
    kill_grace_s: float = 5.0
    update_url: str = ""          # UPDATE_SERVER_URL (company update server); empty -> Publish disabled
    publish_key: str = ""         # UPDATE_PUBLISH_KEY (publisher key on the update server); empty -> Publish disabled
    update_timeout_s: float = 120.0
    submissions_poll_s: float = 0.0   # SUBMISSIONS_POLL_S (env default 60): fetch customer submissions from the update server; 0 = off
    max_submission_mb: int = 500      # TRAINER_MAX_SUBMISSION_MB: largest submission zip accepted
    # trainer SOFTWARE updates ("System updates" tab, app/software.py; the launcher does the actual switch)
    software_pubkey: str = ""         # TRAINER_SOFTWARE_PUBKEY: company ed25519 public key (base64); empty = updates off
    software_base: str | None = None  # TRAINER_BASE (set by the launcher / baked into the image as /app/launcher/BASE)
    software_running: str = "builtin" # TRAINER_RUNNING: "builtin" or the installed version the launcher started
    software_launcher: bool = False   # TRAINER_LAUNCHER=1: started by `python -m launcher --module trainer`
    software_builtin_version: str | None = None   # TRAINER_BUILTIN_VERSION (the image's own version)
    software_keep: int = 5            # TRAINER_SOFTWARE_KEEP: installed versions kept in /data/software/versions
    software_max_mb: int = 50         # TRAINER_SOFTWARE_MAX_MB: largest software package download
    software_switch_timeout_s: float = 60.0   # TRAINER_SWITCH_TIMEOUT_S (shown in the UI; enforced by the launcher)
    software_check_s: float = 0.0     # TRAINER_SOFTWARE_CHECK_S (env default 3600): look for new trainer versions; 0 = button only

    @classmethod
    def from_env(cls) -> "Config":
        e = os.environ
        return cls(
            data=Path(e.get("DATA_DIR", "/data")),
            weights=Path(e.get("WEIGHTS_DIR", "/weights")),
            threads=_threads(e.get("TORCH_THREADS")),
            keep_models=int(e.get("KEEP_MODELS", "5")),
            min_free_disk_mb=int(e.get("MIN_FREE_DISK_MB", "1500")),
            update_url=(e.get("UPDATE_SERVER_URL") or "").strip().rstrip("/"),
            publish_key=(e.get("UPDATE_PUBLISH_KEY") or "").strip(),
            submissions_poll_s=float(e.get("SUBMISSIONS_POLL_S") or 60),
            max_submission_mb=int(e.get("TRAINER_MAX_SUBMISSION_MB") or 500),
            software_pubkey=(e.get("TRAINER_SOFTWARE_PUBKEY") or "").strip(),
            software_base=_image_base(),
            software_running=(e.get("TRAINER_RUNNING") or "builtin").strip(),
            software_launcher=e.get("TRAINER_LAUNCHER") == "1",
            software_builtin_version=(e.get("TRAINER_BUILTIN_VERSION") or "").strip() or None,
            software_keep=int(e.get("TRAINER_SOFTWARE_KEEP") or 5),
            software_max_mb=int(e.get("TRAINER_SOFTWARE_MAX_MB") or 50),
            software_switch_timeout_s=float(e.get("TRAINER_SWITCH_TIMEOUT_S") or 60),
            software_check_s=float(e.get("TRAINER_SOFTWARE_CHECK_S") or 3600),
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
