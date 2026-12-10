"""Release storage in the update server's own volume (UPDATE_DATA, default /data). Files only, no database:

  releases/<key>/state.json                     {"last_release": N}  (release numbers are never reused)
  releases/<key>/<release>/package.zip          the package exactly as published
  releases/<key>/<release>/release.json         key, release, manifest summary, package_sha256/bytes, notes, customers, published
  clients/<customer>.json                       last check-in of that customer
  .tmp/                                         uploads in progress (same filesystem => atomic renames)

A release directory is staged under releases/<key>/.tmp-* and renamed into place, so readers see a complete release or
nothing. Unpublish renames it to .del-* first, then deletes it.
"""
import json
import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

KEY_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")                 # model key = model line ("pen-mouse")
CUSTOMER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$")
MAX_RELEASE = 10**9
SUMMARY = ("id", "name", "version", "classes", "imgsz", "task", "sha256", "onnx_bytes")


class Conflict(Exception):
    pass


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z"


def key_slug(name) -> str:
    """Default model key from a model name: "Pen + Mouse" -> "pen-mouse" ([a-z0-9-], max 40)."""
    s = re.sub(r"[^a-z0-9]+", "-", str(name or "").lower()).strip("-")[:40].strip("-")
    return s or "model"


def write_json_atomic(path: Path, obj) -> None:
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


def valid_release(release) -> bool:
    return isinstance(release, int) and not isinstance(release, bool) and 1 <= release <= MAX_RELEASE


class Store:
    def __init__(self, data):
        self.data = Path(data)
        self.releases_dir = self.data / "releases"
        self.clients_dir = self.data / "clients"
        self.tmp = self.data / ".tmp"
        self._lock = threading.Lock()

    def ensure(self):
        for d in (self.releases_dir, self.clients_dir, self.tmp):
            d.mkdir(parents=True, exist_ok=True)

    # ---- releases ----
    def keys(self) -> list:
        try:
            return sorted(d.name for d in self.releases_dir.iterdir() if d.is_dir() and KEY_RE.match(d.name))
        except OSError:
            return []

    def releases(self, key) -> list:
        """Releases of one key, newest first."""
        if not KEY_RE.match(key or ""):
            return []
        out = []
        try:
            dirs = [d for d in (self.releases_dir / key).iterdir() if d.is_dir() and d.name.isdigit()]
        except OSError:
            return out
        for d in dirs:
            r = read_json(d / "release.json")
            if isinstance(r, dict) and r.get("release") == int(d.name) and (d / "package.zip").is_file():
                out.append(r)
        out.sort(key=lambda r: r["release"], reverse=True)
        return out

    def get(self, key, release):
        if not KEY_RE.match(key or "") or not valid_release(release):
            return None
        d = self.releases_dir / key / str(release)
        r = read_json(d / "release.json")
        return r if isinstance(r, dict) and (d / "package.zip").is_file() else None

    def package_path(self, key, release) -> Path:
        return self.releases_dir / key / str(release) / "package.zip"

    def publish(self, upload: Path, manifest: dict, key: str, notes: str, customers: list, package_sha256: str, package_bytes: int) -> dict:
        """Move `upload` (a validated package in self.tmp) into a new release of `key`. Raises Conflict on a duplicate."""
        kdir = self.releases_dir / key
        with self._lock:
            for r in self.releases(key):
                if r.get("package_sha256") == package_sha256:
                    raise Conflict(f"this package is already published as {key} release {r['release']}")
                if (r.get("manifest") or {}).get("id") == manifest["id"]:
                    raise Conflict(f"model {manifest['id']} is already published as {key} release {r['release']}")
            kdir.mkdir(parents=True, exist_ok=True)
            state = read_json(kdir / "state.json", {}) or {}
            existing = [r["release"] for r in self.releases(key)]
            n = max([int(state.get("last_release") or 0)] + existing) + 1
            rel = {"key": key, "release": n, "manifest": {k: manifest.get(k) for k in SUMMARY},
                   "package_sha256": package_sha256, "package_bytes": package_bytes, "notes": notes,
                   "customers": customers, "published": now_iso()}
            stage = kdir / f".tmp-{uuid.uuid4().hex[:12]}"
            stage.mkdir()
            try:
                os.replace(upload, stage / "package.zip")
                write_json_atomic(stage / "release.json", rel)
                write_json_atomic(kdir / "state.json", {"last_release": n})     # number is burnt even if the rename fails
                os.rename(stage, kdir / str(n))
                stage = None
            finally:
                if stage is not None:
                    shutil.rmtree(stage, ignore_errors=True)
            return rel

    def delete(self, key, release) -> bool:
        with self._lock:
            if self.get(key, release) is None:
                return False
            d = self.releases_dir / key / str(release)
            trash = self.releases_dir / key / f".del-{release}-{uuid.uuid4().hex[:8]}"
            os.rename(d, trash)
            shutil.rmtree(trash, ignore_errors=True)
            return True

    # ---- clients ----
    def record_checkin(self, customer, info: dict) -> None:
        prev = read_json(self.clients_dir / f"{customer}.json", {}) or {}
        write_json_atomic(self.clients_dir / f"{customer}.json", {**info, "customer": customer, "checks": int(prev.get("checks") or 0) + 1})

    def clients(self) -> list:
        out = []
        try:
            files = sorted(self.clients_dir.glob("*.json"))
        except OSError:
            return out
        for p in files:
            c = read_json(p)
            if isinstance(c, dict) and CUSTOMER_RE.match(str(c.get("customer") or "")) and p.stem == c["customer"]:
                out.append(c)
        return out
