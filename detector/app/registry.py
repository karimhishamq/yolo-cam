"""Installed custom models: <DETECTOR_DATA>/models/<id>/{model.onnx, manifest.json, install.json}.

Only the installer (app.install_model) writes here, always via tmp dir + rename, so a directory either is a complete
install or does not exist. The server reads the directory on demand (cheap: a few small JSON files), so models installed
or removed while it runs show up without a restart. Loaded ONNX sessions are cached (LRU) and keyed by the install
signature, so a re-install of the same id is picked up by new selections.
"""
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

from .package import ID_RE, PackageError, validate_manifest

log = logging.getLogger("detector")
CUSTOM = "custom"              # WS alias: the newest installed custom model
PREFIX = "custom:"             # WS selector for one model: "custom:<id>"
UPDATE_FIELDS = ("key", "release", "rollback_from")   # install.json of models installed by the update client
FAIL_RETRY_S = 30.0            # a model that failed to load is not retried more often than this


def _read_json(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def is_custom_selector(sel) -> bool:
    return sel == CUSTOM or (isinstance(sel, str) and sel.startswith(PREFIX) and bool(ID_RE.match(sel[len(PREFIX):])))


class Registry:
    def __init__(self, root):
        self.root = Path(root)

    def path(self, mid) -> Path:
        return self.root / mid

    def _entry(self, d: Path):
        man = _read_json(d / "manifest.json")
        try:
            man = validate_manifest(man)
        except PackageError as e:
            log.warning("ignoring %s: %s", d, e)
            return None
        if man["id"] != d.name or not (d / "model.onnx").is_file():
            log.warning("ignoring %s: id/dir mismatch or model.onnx missing", d)
            return None
        inst = _read_json(d / "install.json") or {}
        try:
            sig = (d / "manifest.json").stat().st_mtime_ns
        except OSError:
            return None
        upd = {k: inst.get(k) for k in UPDATE_FIELDS} if inst.get("source") == "update" and isinstance(inst.get("key"), str) else {}
        return {**man, "installed": inst.get("installed"), "installed_ns": inst.get("installed_ns") or 0, "source": inst.get("source"),
                **upd, "dir": str(d), "sig": sig}

    def list(self) -> list:
        """Valid installs, newest install first (ties: id)."""
        out = []
        try:
            dirs = [d for d in self.root.iterdir() if d.is_dir() and not d.name.startswith(".")]
        except OSError:
            return out
        for d in dirs:
            e = self._entry(d)
            if e:
                out.append(e)
        out.sort(key=lambda e: (e["installed_ns"], e.get("installed") or "", e["id"]), reverse=True)
        return out

    def get(self, mid):
        if not isinstance(mid, str) or not ID_RE.match(mid):
            return None
        d = self.path(mid)
        return self._entry(d) if d.is_dir() else None

    def resolve(self, selector):
        """"custom" -> newest install; "custom:<id>" -> that model; else None."""
        if selector == CUSTOM:
            lst = self.list()
            return lst[0] if lst else None
        if isinstance(selector, str) and selector.startswith(PREFIX):
            return self.get(selector[len(PREFIX):])
        return None


def public(entry) -> dict:
    """What /api/detect/models shows for a custom model (no filesystem paths)."""
    keep = ("name", "version", "classes", "imgsz", "task", "installed", "created", "base", "metrics", "source", "key", "release", "rollback_from",
            "thresholds")       # per-object thresholds (V5 trainer packages); None for older models
    return {"id": PREFIX + entry["id"], "kind": "custom", "model_id": entry["id"], **{k: entry.get(k) for k in keep}}


class ModelCache:
    """LRU of loaded custom Detectors. get() blocks while loading: call it from the loader thread, never the event loop."""

    def __init__(self, loader, threads, size=3, retry_s=FAIL_RETRY_S):
        self.loader, self.threads, self.size, self.retry_s = loader, threads, max(1, size), retry_s
        self._items = OrderedDict()     # (id, sig) -> detector
        self._failed = {}               # (id, sig) -> (monotonic time, message)
        self._lock = threading.Lock()

    def get(self, entry):
        key = (entry["id"], entry["sig"])
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
            f = self._failed.get(key)
            if f and time.monotonic() - f[0] < self.retry_s:
                raise RuntimeError(f[1])
            try:
                det = self.loader(os.path.join(entry["dir"], "model.onnx"), None, self.threads)
                det.names = list(entry["classes"])          # manifest is the source of truth (installer checked the ONNX agrees)
            except Exception as e:  # noqa: BLE001 - a bad model must never take the detector down
                msg = "load failed for %s: %s" % (entry["id"], e)
                self._failed[key] = (time.monotonic(), msg)
                log.warning("custom model unavailable: %s", msg)
                raise RuntimeError(msg) from None
            self._failed.pop(key, None)
            for k in [k for k in self._items if k[0] == entry["id"]]:
                del self._items[k]                           # older install of the same id
            self._items[key] = det
            while len(self._items) > self.size:
                self._items.popitem(last=False)              # sessions still used by a connection stay alive until it drops them
            log.info("custom model loaded: %s v%s (%d classes, imgsz %s)", entry["id"], entry.get("version"), len(entry["classes"]),
                     getattr(det, "size", "?"))
            return det

    def loaded_ids(self):
        with self._lock:
            return [k[0] for k in self._items]
