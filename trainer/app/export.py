"""Model package export: the ONLY way a trained model leaves the trainer (no runtime link to any detector).

Package = zip with exactly two members at its root (format owned by docs/architecture.md, validated by the detector's
installer):
  model.onnx     the exported ONNX (static input = training imgsz)
  manifest.json  {schema_version: 1, id, name, version, classes, imgsz, task, created, exported, base, metrics,
                  best_epoch, dataset_counts, sha256 (of model.onnx), onnx_bytes, producer,
                  thresholds?, threshold_info?}   (optional per-object confidence thresholds, trainer V5+)
Never included: best.pt (pickle; also the trainable weights) and any images/labels.
"""
import hashlib
import io
import json
import math
import re
import zipfile

from . import registry
from .util import now_iso

SCHEMA_VERSION = 1
MEMBERS = ("model.onnx", "manifest.json")


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def version_of(meta) -> str:
    """Explicit meta.version, else derived from the creation time (sortable, unique per training run)."""
    if meta.get("version"):
        return str(meta["version"])
    digits = re.sub(r"\D", "", str(meta.get("created") or ""))
    return f"{digits[:8]}.{digits[8:14]}" if len(digits) >= 14 else "1"


def manifest(cfg, mid) -> dict:
    meta = registry.get_model(cfg, mid)
    onnx = cfg.models / mid / "model.onnx"
    base = str(meta.get("base") or "")
    return {
        "schema_version": SCHEMA_VERSION,
        "id": meta["id"],
        "name": meta.get("name") or meta["id"],
        "version": version_of(meta),
        "classes": list(meta.get("classes") or []),
        "imgsz": int(meta.get("imgsz") or 0),
        "task": "detect" if base and "-seg" not in base else "segment",   # all current bases are -seg
        "created": meta.get("created"),
        "exported": now_iso(),
        "base": meta.get("base"),
        "metrics": meta.get("metrics") or {},
        "best_epoch": meta.get("best_epoch"),
        "dataset_counts": meta.get("dataset_counts") or {},
        "sha256": _sha256(onnx),
        "onnx_bytes": onnx.stat().st_size,
        "producer": "yolo-cam-trainer",
        **thresholds_of(meta),
    }


def thresholds_of(meta) -> dict:
    """Optional per-object confidence thresholds (trainer V5+): {"thresholds": {class: float}, "threshold_info": {...}}.
    Top-level OPTIONAL keys: every detector validator (V1-V4 included) keeps unknown manifest keys and does not check
    them, so older detectors install the package unchanged and simply use their Conf slider. Omitted when the model
    has none (trained before V5, or the computation failed)."""
    thr = meta.get("thresholds")
    names = set(meta.get("classes") or [])
    if not isinstance(thr, dict):
        return {}
    thr = {k: float(v) for k, v in thr.items() if k in names and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)}
    if not thr:
        return {}
    out = {"thresholds": thr}
    if isinstance(meta.get("threshold_info"), dict):
        out["threshold_info"] = meta["threshold_info"]
    return out


def build_package(cfg, mid) -> tuple[bytes, dict]:
    """Zip bytes + manifest. In memory: models are tens of MB at most, and nothing is left behind on disk."""
    man = manifest(cfg, mid)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(cfg.models / mid / "model.onnx", "model.onnx")
        z.writestr("manifest.json", json.dumps(man, indent=1, ensure_ascii=False))
    return buf.getvalue(), man


def filename(man) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", man["name"]).strip("-") or "model"
    return f"yolo-cam-model-{safe}-{man['version']}.zip"
