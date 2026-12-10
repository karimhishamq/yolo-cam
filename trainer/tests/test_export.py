"""Model package export (GET /api/train/models/{id}/export): contents, no best.pt/images, sha256."""
import hashlib
import io
import json
import zipfile

from app import export
from test_api import client  # noqa: F401  (fixture)


def mk_model(cfg, mid="m20261210-143005-bottle", **meta):
    d = cfg.models / mid
    d.mkdir(parents=True)
    (d / "model.onnx").write_bytes(b"\x08\x07fake-onnx-bytes" * 1000)
    (d / "best.pt").write_bytes(b"\x80\x02pickle")
    m = {"id": mid, "name": "bottle", "classes": ["bottle", "cup"], "imgsz": 480, "created": "2026-12-10T14:30:05Z",
         "dataset_id": "d1", "metrics": {"mAP50_mask": 0.91}, "best_epoch": 12, "base": "yolo26n-seg.pt",
         "train": {"epochs": 60}, "dataset_counts": {"train_images": 100, "val_images": 20, "per_class": {"bottle": {"train": 90, "val": 18}}},
         "seconds": 812.5, "onnx_bytes": 1}
    m.update(meta)
    (d / "meta.json").write_text(json.dumps(m))
    return d


def test_export_package_contents(client, cfg):  # noqa: F811
    d = mk_model(cfg)
    (cfg.datasets / "d1" / "images" / "train").mkdir(parents=True)
    (cfg.datasets / "d1" / "images" / "train" / "0.jpg").write_bytes(b"jpg")
    r = client.get("/api/train/models/m20261210-143005-bottle/export")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    assert 'filename="yolo-cam-model-bottle-20261210.143005.zip"' in r.headers["content-disposition"]
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert sorted(z.namelist()) == ["manifest.json", "model.onnx"]                  # never best.pt, never images
    assert not any(n.endswith((".pt", ".jpg", ".png")) for n in z.namelist())
    onnx = z.read("model.onnx")
    assert onnx == (d / "model.onnx").read_bytes()
    m = json.loads(z.read("manifest.json"))
    assert m["sha256"] == hashlib.sha256(onnx).hexdigest() == r.headers["x-model-sha256"]
    assert m["schema_version"] == 1 and m["id"] == "m20261210-143005-bottle" and m["name"] == "bottle"
    assert m["version"] == "20261210.143005" and m["classes"] == ["bottle", "cup"] and m["imgsz"] == 480
    assert m["task"] == "segment" and m["base"] == "yolo26n-seg.pt" and m["metrics"] == {"mAP50_mask": 0.91}
    assert m["dataset_counts"]["train_images"] == 100 and m["created"] == "2026-12-10T14:30:05Z" and m["exported"]
    assert m["onnx_bytes"] == len(onnx)
    assert (d / "best.pt").exists()                                                  # export never touches the registry


def test_export_unknown_or_bad_id_404(client, cfg):  # noqa: F811
    assert client.get("/api/train/models/nope/export").status_code == 404
    assert client.get("/api/train/models/..%2Fx/export").status_code == 404
    d = mk_model(cfg, "m-no-onnx")
    (d / "model.onnx").unlink()
    assert client.get("/api/train/models/m-no-onnx/export").status_code == 404


def test_version_and_task_rules(cfg):
    assert export.version_of({"version": 4}) == "4"
    assert export.version_of({"created": "2026-01-02T03:04:05Z"}) == "20260102.030405"
    assert export.version_of({}) == "1"
    mk_model(cfg, "box", base="yolo26n.pt")
    assert export.manifest(cfg, "box")["task"] == "detect"
