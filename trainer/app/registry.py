"""Trained-model registry under /data/models/<id>/{model.onnx, best.pt, meta.json}.

The trainer never talks to a detector. Models leave this registry only as an exported package (app/export.py).
"""
import shutil

from .util import read_json


class NotFound(Exception): pass


def _valid_id(mid) -> bool:
    return bool(mid) and "/" not in mid and "\\" not in mid and ".." not in mid and not mid.startswith(".")


def list_models(cfg) -> list:
    out = []
    if cfg.models.exists():
        for d in cfg.models.iterdir():
            if d.is_dir() and not d.name.startswith("."):
                m = read_json(d / "meta.json")
                if m and (d / "model.onnx").exists():
                    out.append(m)
    out.sort(key=lambda m: m.get("created", ""), reverse=True)
    return out


def get_model(cfg, mid) -> dict:
    m = read_json(cfg.models / mid / "meta.json") if _valid_id(mid) else None
    if not m or not (cfg.models / mid / "model.onnx").exists():
        raise NotFound(mid)
    return m


def delete_model(cfg, mid) -> None:
    get_model(cfg, mid)
    shutil.rmtree(cfg.models / mid)


def prune(cfg, keep=None) -> list:
    """Keep the newest 'keep' models (default cfg.keep_models). Exported packages are independent copies."""
    keep = cfg.keep_models if keep is None else keep
    removed = []
    for m in list_models(cfg)[keep:]:
        shutil.rmtree(cfg.models / m["id"], ignore_errors=True)
        removed.append(m["id"])
    return removed
