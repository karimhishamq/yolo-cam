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


def slug(s: str) -> str:
    out = "".join(c.lower() if c.isalnum() else "-" for c in s).strip("-")
    while "--" in out:
        out = out.replace("--", "-")
    return out[:30] or "model"


def same_origin(headers) -> bool:
    """Browsers send Origin on cross-site POST/PATCH/DELETE. Without this check any page open in the user's browser could
    drive the trainer on http://localhost:<port> (a form or text/plain POST needs no CORS preflight): delete models,
    start jobs, publish to customers. No Origin = not a browser (curl, scripts, tests): allowed. "null" is refused.
    (Same rule as the detector; a reverse proxy in front must forward the original Host header.)"""
    from urllib.parse import urlsplit
    origin = headers.get("origin")
    if origin is None:
        return True
    try:
        netloc = urlsplit(origin).netloc.lower()
    except ValueError:
        return False
    return bool(netloc) and netloc == (headers.get("host") or "").lower()
