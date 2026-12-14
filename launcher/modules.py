"""What differs between the modules the launcher can run. Everything else (package format, verification, data layout,
switch / rollback state machine) is the same for the detector and the trainer.

Select with `python -m launcher --module trainer` or env LAUNCHER_MODULE (default: detector, so the detector image keeps
working unchanged). Single settings can be overridden by env, see supervisor.from_env.
"""
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Module:
    kind: str               # manifest "kind"; a launcher / app accepts only packages of its own kind
    prefix: str             # env prefix: <prefix>_SOFTWARE_PUBKEY, <prefix>_BASE, <prefix>_RUNNING, ...
    version_const: str      # constant in app/__init__.py holding the version name (V<n>)
    required: tuple         # files every package of this kind must contain
    app: str                # uvicorn target, run with --app-dir <version root>
    port: int
    health_path: str        # must answer 200 for a trial to be committed
    uvicorn_args: tuple     # extra uvicorn flags
    data_env: str           # env naming the module's data volume (holds software/)
    data_default: str
    stop_timeout_s: float   # SIGTERM -> SIGKILL of the child
    base_inputs: tuple      # files of the module directory hashed into the base id (with launcher/*.py)
    base_pins: tuple        # ((label, package, file), ...): pinned library versions shown in the base id

    @property
    def init_version_re(self):
        return re.compile(rf"""^{re.escape(self.version_const)}\s*=\s*["']([^"'\r\n]+)["']\s*$""", re.M)


DETECTOR = Module(
    kind="detector", prefix="DETECTOR", version_const="DETECTOR_VERSION", required=("app/__init__.py", "app/server.py"),
    app="app.server:app", port=8765, health_path="/api/detect/health",
    uvicorn_args=("--ws-max-size", "8388608", "--no-access-log", "--no-server-header"),
    data_env="DETECTOR_DATA", data_default="/data", stop_timeout_s=8.0,
    base_inputs=("Dockerfile", "requirements.txt", "requirements-teach.txt"),
    base_pins=(("ort", "onnxruntime", "requirements.txt"), ("ul", "ultralytics", "requirements-teach.txt")))

# The trainer's libraries are pinned inline in its Dockerfile (no requirements.txt). torch comes in unpinned through
# ultralytics (CPU wheel index), so it is not part of the id's readable part (the Dockerfile hash still is).
# --timeout-graceful-shutdown: open progress streams (SSE) must not keep the trainer from stopping; the app's shutdown
# handler then stops a running job's worker processes (app/jobs.py JobManager.shutdown).
TRAINER = Module(
    kind="trainer", prefix="TRAINER", version_const="TRAINER_VERSION", required=("app/__init__.py", "app/main.py"),
    app="app.main:app", port=8800, health_path="/api/train/health",
    uvicorn_args=("--log-level", "warning", "--timeout-graceful-shutdown", "5"),
    data_env="DATA_DIR", data_default="/data", stop_timeout_s=20.0,
    base_inputs=("Dockerfile",),
    base_pins=(("ul", "ultralytics", "Dockerfile"),))

MODULES = {m.kind: m for m in (DETECTOR, TRAINER)}


def get(module) -> Module:
    """Module from a Module or a kind name ('detector' | 'trainer'); ValueError otherwise."""
    if isinstance(module, Module):
        return module
    try:
        return MODULES[module]
    except (KeyError, TypeError):
        raise ValueError(f"unknown module {module!r} (expected one of {', '.join(MODULES)})") from None
