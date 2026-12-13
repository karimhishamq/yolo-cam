import json
import os
import time
import uuid
from pathlib import Path


def write_json_atomic(path: Path, obj) -> None:
    """tmp file + fsync + rename: readers never see a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z"


def kill_group(proc, sig=None):
    """Kill a subprocess started with start_new_session=True together with its children (Linux: process group).
    Windows (tests only): os.killpg does not exist -> kill the process itself."""
    import signal
    if proc is None:
        return
    if hasattr(os, "killpg"):
        try:
            os.killpg(os.getpgid(proc.pid), sig if sig is not None else signal.SIGKILL)
            return
        except (OSError, ProcessLookupError):
            pass
    try:
        if sig is not None and sig != getattr(signal, "SIGKILL", None):
            proc.terminate()
        else:
            proc.kill()
    except OSError:
        pass
