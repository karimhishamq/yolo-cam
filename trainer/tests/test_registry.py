import json

import pytest

from app import registry


def mk(cfg, mid, created, classes=("a",)):
    d = cfg.models / mid
    d.mkdir(parents=True)
    (d / "model.onnx").write_bytes(b"onnx")
    (d / "meta.json").write_text(json.dumps({"id": mid, "name": mid, "classes": list(classes), "created": created, "imgsz": 480}))


def test_retention_keeps_newest(cfg):
    for i in range(1, 9):
        mk(cfg, f"m{i}", f"2026-01-0{i}")
    removed = registry.prune(cfg, keep=5)
    left = {m["id"] for m in registry.list_models(cfg)}
    assert left == {"m8", "m7", "m6", "m5", "m4"} and set(removed) == {"m1", "m2", "m3"}


def test_delete_and_bad_ids(cfg):
    mk(cfg, "m1", "1"); mk(cfg, "m2", "2")
    registry.delete_model(cfg, "m2")
    assert [m["id"] for m in registry.list_models(cfg)] == ["m1"]
    for bad in ("../x", "m2", ".hidden", "a\\b", ""):
        with pytest.raises(registry.NotFound):
            registry.get_model(cfg, bad)
    assert not (cfg.models / "active.json").exists()          # no detector coupling file any more
