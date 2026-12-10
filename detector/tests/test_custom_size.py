"""Custom (user-trained) models: non-640 input size read from the ONNX, class names from metadata."""
import cv2
import numpy as np
import pytest
import app.detector as D
from conftest import make_onnx
from test_detector import _proto_from_gt, _iou


# ---- model-specific input size ----
def test_parse_names():
    assert D.parse_names("{0: 'bottle', 1: 'cup'}") == ["bottle", "cup"]
    assert D.parse_names("garbage(") is None and D.parse_names("") is None


@pytest.mark.parametrize("w,h", [(1280, 720), (640, 480), (450, 800)])
def test_real_onnx_480_input_names_and_polygon(tmp_path, w, h):
    p = tmp_path / "m.onnx"
    make_onnx(p)
    det = D.Detector(str(p), None, 2)
    assert det.size == 480 and det.names == ["bottle", "cup"]
    img = np.zeros((h, w, 3), np.uint8)
    _, _, ms, dets = det.detect(img, 0.35)
    assert len(dets) == 1 and dets[0]["name"] == "bottle"
    # letterbox space 0.2..0.6 of 480 -> original px
    _, r, px, py = D.letterbox(img, 480)
    d = dets[0]
    assert abs(d["x1"] - max(0, (96 - px) / r)) < 1.5 and abs(d["y2"] - min(h, (288 - py) / r)) < 1.5
    gt = np.zeros((h, w), np.uint8)
    cv2.rectangle(gt, (int(d["x1"]), int(d["y1"])), (int(d["x2"]), int(d["y2"])), 1, -1)
    assert d["poly"] and _iou(d["poly"], gt) > 0.85


def test_synthetic_ellipse_mask_mapping_at_480():
    for (w, h) in [(800, 450), (450, 800), (1280, 720)]:
        gt = np.zeros((h, w), np.uint8)
        cv2.ellipse(gt, (w // 2, h // 2), (w // 4, h // 5), 20, 0, 360, 1, -1)
        ys, xs = np.nonzero(gt)
        bbox = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32)
        _, r, px, py = D.letterbox(np.zeros((h, w, 3), np.uint8), 480)
        o = np.zeros((1, 300, 38), np.float32)
        o[0, 0, :6] = [bbox[0] * r + px, bbox[1] * r + py, bbox[2] * r + px, bbox[3] * r + py, 0.9, 1]
        o[0, 0, 6] = 1.0
        protos = np.full((1, 32, 120, 120), -8.0, np.float32)
        protos[0, 0] = _proto_from_gt(gt, r, px, py, size=480)
        det = D.Detector.__new__(D.Detector)
        det.size, det.names, det.run = 480, ["a", "b"], lambda x: ([o, protos] if x.shape == (1, 3, 480, 480) else 1 / 0)
        _, _, _, dets = det.detect(np.zeros((h, w, 3), np.uint8), 0.35)
        assert dets[0]["name"] == "b" and _iou(dets[0]["poly"], gt) > 0.9, (w, h)


def test_coco_default_size_unchanged():
    assert D.Detector.size == 640


def test_unknown_class_id_gets_fallback_name():
    det = D.Detector.__new__(D.Detector)
    det.names = ["only"]
    assert det._name(0) == "only" and det._name(7) == "7"
