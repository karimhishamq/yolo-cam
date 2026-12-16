"""Per-object confidence thresholds (V5): package compatibility (old + new validators), registry/model info,
per-class filtering in Detector.detect and over the WebSocket."""
import json

import numpy as np
import pytest

import app.detector as D
import legacy_package_v4 as legacy
from app.install_model import install
from app.package import inspect_onnx, validate_manifest
from app.registry import Registry, public
from conftest import jpg, make_onnx, make_package, manifest_for
from test_detector import _fake_detector
from test_server import _frame, _install, client, env  # noqa: F401  (fixtures)

INFO = {"basis": "held_out_frames", "method": "max F1", "classes": {"bottle": {"threshold": 0.52, "precision": 0.9, "recall": 0.8,
                                                                               "f1": 0.85, "val_instances": 30, "status": "ok"}}}


def v5_manifest(onnx_bytes, **kw):
    """A manifest exactly as the V5 trainer's export writes it (optional thresholds + threshold_info at top level)."""
    m = manifest_for(onnx_bytes, exported="2026-12-15T10:00:00Z", best_epoch=12, dataset_counts={"train_images": 10},
                     producer="yolo-cam-trainer", thresholds={"bottle": 0.52, "cup": 0.31}, threshold_info=INFO, **kw)
    m["onnx_bytes"] = len(onnx_bytes)
    return m


# ---------------- package compatibility ----------------
def test_v5_manifest_passes_the_v1_v4_validator_unchanged(tmp_path):
    onnx = make_onnx(tmp_path / "m.onnx")
    m = v5_manifest(onnx.read_bytes())
    old = legacy.validate_manifest(json.loads(json.dumps(m)))          # what a never-updated customer detector does
    assert old["thresholds"] == {"bottle": 0.52, "cup": 0.31} and old["threshold_info"] == INFO   # kept, ignored
    legacy.check_onnx_matches(old, inspect_onnx(onnx))                # deep ONNX check of the old installer: no complaint


def test_v5_validator_normalises_thresholds_leniently(tmp_path):
    data = make_onnx(tmp_path / "m.onnx").read_bytes()
    m = validate_manifest(v5_manifest(data))
    assert m["thresholds"] == {"bottle": 0.52, "cup": 0.31}
    m = validate_manifest(manifest_for(data, thresholds={"bottle": 1.7, "cup": -1, "ghost": 0.5, "x": "0.5"}))
    assert m["thresholds"] == {"bottle": 0.99, "cup": 0.01}                 # clamped; unknown class / non-number dropped
    for bad in ("0.5", [0.5], {"bottle": float("nan")}, {"bottle": True}, {}):
        assert "thresholds" not in validate_manifest(manifest_for(data, thresholds=bad))   # never a reason to refuse
    assert "thresholds" not in validate_manifest(manifest_for(data))        # pre-V5 package


def test_v5_package_installs_and_model_info_exposes_thresholds(tmp_path):
    root = tmp_path / "models"
    data = make_onnx(tmp_path / "src.onnx").read_bytes()
    p = make_package(tmp_path / "p.zip", tmp_path, manifest=v5_manifest(data))
    install(p, root=root)
    e = Registry(root).get("m20261210-120000-bottle")
    assert e["thresholds"] == {"bottle": 0.52, "cup": 0.31}
    pub = public(e)
    assert pub["thresholds"] == {"bottle": 0.52, "cup": 0.31} and "threshold_info" not in pub and "dir" not in pub
    make_package(tmp_path / "old.zip", tmp_path, id="old-model")
    install(tmp_path / "old.zip", root=root)
    assert public(Registry(root).get("old-model"))["thresholds"] is None


# ---------------- effective thresholds ----------------
def test_class_conf_formula():
    cls = ["pen", "mouse", "cup"]
    thr = {"pen": 0.52, "mouse": 0.31}
    assert D.class_conf(cls, None, 0.35) is None and D.class_conf(cls, {}, 0.35) is None
    assert D.class_conf(cls, thr, 0.35) == pytest.approx([0.52, 0.31, 0.35])          # default slider: computed values
    assert D.class_conf(cls, thr, 0.55) == pytest.approx([0.72, 0.51, 0.55])          # slider shifts all
    assert D.class_conf(cls, thr, 0.05) == pytest.approx([0.22, 0.05, 0.05])          # clamped at 0.05
    assert D.class_conf(cls, {"pen": 0.9}, 0.95)[0] == pytest.approx(0.95)            # clamped at 0.95
    # stabiliser: client sends conf = slider * 0.6 and slider -> every class threshold scaled by 0.6
    assert D.class_conf(cls, thr, 0.21, 0.35) == pytest.approx([0.52 * 0.6, 0.31 * 0.6, 0.21])


def _outs(rows):
    o = np.zeros((1, 300, 38), np.float32)
    for i, (c, s) in enumerate(rows):
        x = 20 + 55 * i
        o[0, i, :6] = [x, 200, x + 50, 300, s, c]
        o[0, i, 6] = 1.0
    protos = np.full((1, 32, 160, 160), -8.0, np.float32)
    protos[0, 0] = 8.0
    return [o, protos]


def test_detect_filters_per_class_before_mask_work(monkeypatch):
    seen = []
    real = D.masks_to_polys
    monkeypatch.setattr(D, "masks_to_polys", lambda c, p, b, *a: seen.append(len(c)) or real(c, p, b, *a))
    det = _fake_detector(_outs([(0, 0.5), (0, 0.7), (1, 0.25), (1, 0.15), (2, 0.4)]))
    img = np.zeros((640, 640, 3), np.uint8)
    _, _, _, dets = det.detect(img, 0.35, class_conf=[0.6, 0.2, 0.35])
    assert sorted((d["cls"], d["conf"]) for d in dets) == [(0, 0.7), (1, 0.25), (2, 0.4)]
    assert seen == [3]                                            # only kept detections are masked
    # without class_conf: exactly the old single-threshold behaviour
    _, _, _, dets = det.detect(img, 0.35)
    assert sorted(d["conf"] for d in dets) == [0.4, 0.5, 0.7]
    # class ids beyond the list fall back to conf; exclusion still applies after
    _, _, _, dets = det.detect(img, 0.35, exclude={2}, class_conf=[0.6])
    assert sorted((d["cls"], d["conf"]) for d in dets) == [(0, 0.7)]


def test_detect_raw_head_per_class():
    # raw head [1, 4+nc, A]: anchors with class scores; per-class thresholds after argmax + NMS
    nc, A = 2, 50
    o = np.zeros((1, 4 + nc, A), np.float32)
    for a, (cx, c, s) in enumerate([(100, 0, 0.5), (300, 1, 0.3), (500, 0, 0.8), (600, 1, 0.12)]):
        o[0, :4, a] = [cx, 300, 60, 60]
        o[0, 4 + c, a] = s
    det = _fake_detector([o])
    _, _, _, dets = det.detect(np.zeros((640, 640, 3), np.uint8), 0.35, class_conf=[0.6, 0.25])
    assert sorted((d["cls"], d["conf"]) for d in dets) == [(0, 0.8), (1, 0.3)]


# ---------------- server ----------------
def test_models_endpoint_and_ws_use_per_object_thresholds(client, env):  # noqa: F811
    # fake model: one 'cup' (class 1) detection with score 0.9
    _install(env, "m1", classes=("bottle", "cup"), cls=1, thresholds={"cup": 0.95, "bottle": 0.2})
    _install(env, "m0", classes=("bottle", "cup"), cls=1)
    ms = {m["id"]: m for m in client.get("/api/detect/models").json()["models"]}
    assert ms["custom:m1"]["thresholds"] == {"cup": 0.95, "bottle": 0.2} and ms["custom:m0"]["thresholds"] is None
    assert "thresholds" not in ms["fast"]
    with client.websocket_connect("/api/detect/ws") as ws:
        ws.send_text(json.dumps({"type": "config", "model": "custom:m1", "conf": 0.35}))
        assert _frame(ws, jpg(640, 480))["dets"] == []                       # cup needs 0.95 at the default slider
        ws.send_text(json.dumps({"type": "config", "model": "custom:m1", "conf": 0.25}))
        assert [d["name"] for d in _frame(ws, jpg(640, 480))["dets"]] == ["cup"]   # slider -0.10 -> cup 0.85
        ws.send_text(json.dumps({"type": "config", "model": "custom:m1", "conf": 0.21, "slider": 0.35}))
        assert [d["name"] for d in _frame(ws, jpg(640, 480))["dets"]] == ["cup"]   # stabiliser low cut: 0.95 * 0.6 = 0.57
        ws.send_text(json.dumps({"type": "config", "model": "custom:m1", "conf": 0.35, "slider": 0.35}))
        assert _frame(ws, jpg(640, 480))["dets"] == []
        ws.send_text(json.dumps({"type": "config", "model": "custom:m1", "conf": 0.6, "slider": 0.99}))
        assert [d["name"] for d in _frame(ws, jpg(640, 480))["dets"]] == ["cup"]   # 0.95 (clamped) * 0.6/0.99 = 0.576
        ws.send_text(json.dumps({"type": "config", "model": "custom:m1", "conf": 0.15, "slider": 0.25}))
        assert [d["name"] for d in _frame(ws, jpg(640, 480))["dets"]] == ["cup"]   # 0.85 * 0.6 = 0.51 <= 0.9
        ws.send_text(json.dumps({"type": "config", "model": "custom:m0", "conf": 0.35}))
        assert [d["name"] for d in _frame(ws, jpg(640, 480))["dets"]] == ["cup"]   # no thresholds: conf only
        ws.send_text(json.dumps({"type": "config", "model": "custom:m0", "conf": 0.95}))
        assert _frame(ws, jpg(640, 480))["dets"] == []
        ws.send_text(json.dumps({"type": "config", "model": "fast", "conf": 0.35, "slider": 0.35}))
        assert _frame(ws, jpg(640, 480))["dets"][0]["name"] == "person"        # COCO unaffected


# ---------------- per-object overrides from the page (V6: "class_conf") ----------------
def test_parse_class_conf_validates_and_clamps():
    from app.server import parse_class_conf
    assert parse_class_conf({"pen": 0.6, "mouse": 2, "cup": -1, "x": "0.5", "y": True, "z": float("nan"), "w": None, 3: 0.5}) == \
        {"pen": 0.6, "mouse": 0.95, "cup": 0.05}
    for bad in (None, [], "x", 0.5, [["pen", 0.5]]):
        assert parse_class_conf(bad) == {}


def test_class_conf_with_overrides():
    cls = ["pen", "mouse", "cup"]
    thr = {"pen": 0.52, "mouse": 0.31}
    # absent / empty overrides: exactly the V5 rule
    assert D.class_conf(cls, thr, 0.35, None, None) == D.class_conf(cls, thr, 0.35) == D.class_conf(cls, thr, 0.35, overrides={})
    assert D.class_conf(cls, None, 0.35, overrides={"ghost": 0.8}) is None          # unknown names ignored
    # override replaces the rule for that class and is NOT shifted by the slider; the others still are
    assert D.class_conf(cls, thr, 0.35, overrides={"pen": 0.7}) == pytest.approx([0.7, 0.31, 0.35])
    assert D.class_conf(cls, thr, 0.55, overrides={"pen": 0.7}) == pytest.approx([0.7, 0.51, 0.55])
    assert D.class_conf(cls, thr, 0.35, overrides={"cup": 0.99, "mouse": 0.0}) == pytest.approx([0.52, 0.05, 0.95])   # clamped
    # model without learned thresholds: overrides alone make a per-class list
    assert D.class_conf(cls, None, 0.4, overrides={"mouse": 0.2}) == pytest.approx([0.4, 0.2, 0.4])
    # stabiliser: conf = slider * 0.6 -> overrides scaled by the same factor
    assert D.class_conf(cls, thr, 0.21, 0.35, {"pen": 0.8}) == pytest.approx([0.8 * 0.6, 0.31 * 0.6, 0.21])
    assert D.class_conf(cls, None, 0.21, 0.35, {"cup": 0.5}) == pytest.approx([0.21, 0.21, 0.5 * 0.6])


def test_ws_class_conf_overrides(client, env):  # noqa: F811
    # fake model: one 'cup' (class 1) detection with score 0.9
    _install(env, "m1", classes=("bottle", "cup"), cls=1, thresholds={"cup": 0.95, "bottle": 0.2})
    _install(env, "m0", classes=("bottle", "cup"), cls=1)
    names = lambda r: [d["name"] for d in r["dets"]]  # noqa: E731
    with client.websocket_connect("/api/detect/ws") as ws:
        def cfg(**kw):
            ws.send_text(json.dumps({"type": "config", **kw}))
            return names(_frame(ws, jpg(640, 480)))
        assert cfg(model="custom:m1", conf=0.35) == []                                    # learned cup 0.95
        assert cfg(model="custom:m1", conf=0.35, slider=0.35, class_conf={"cup": 0.8}) == ["cup"]   # manual 0.8
        assert cfg(model="custom:m1", conf=0.35, slider=0.35, class_conf={"cup": 1.5}) == []        # clamped to 0.95
        assert cfg(model="custom:m1", conf=0.35, slider=0.35, class_conf={"cup": "0.1", "ghost": 0.1}) == []   # bad / unknown ignored
        assert cfg(model="custom:m1", conf=0.35, slider=0.35, class_conf=[0.1, 0.1]) == []                 # not a map: ignored
        assert cfg(model="custom:m1", conf=0.35, slider=0.35, class_conf=None) == []
        # a manual value is not shifted by the slider: slider 0.95 would push cup far above 0.9
        assert cfg(model="custom:m1", conf=0.95, class_conf={"cup": 0.85}) == ["cup"]
        # stabiliser: conf = 0.6 * slider; manual 0.95 (clamped) scaled to 0.57 <= 0.9
        assert cfg(model="custom:m1", conf=0.21, slider=0.35, class_conf={"cup": 0.95}) == ["cup"]
        assert cfg(model="custom:m1", conf=0.35, slider=0.35, class_conf={"cup": 0.95}) == []
        # config without class_conf: back to the V5 rule (old pages)
        assert cfg(model="custom:m1", conf=0.35) == []
        # model without learned thresholds: an override still applies
        assert cfg(model="custom:m0", conf=0.35) == ["cup"]
        assert cfg(model="custom:m0", conf=0.35, slider=0.35, class_conf={"cup": 0.92}) == []
        assert cfg(model="custom:m0", conf=0.35, slider=0.35, class_conf={"bottle": 0.92}) == ["cup"]
        # COCO ignores class_conf
        assert cfg(model="fast", conf=0.35, slider=0.35, class_conf={"person": 0.95}) == ["person"]
