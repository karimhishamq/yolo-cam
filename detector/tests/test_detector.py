import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from app.coco import COCO_NAMES
from app.detector import letterbox, unletterbox, decode, to_tensor


def test_names():
    assert len(COCO_NAMES) == 80 and COCO_NAMES[0] == "person" and COCO_NAMES[5] == "bus"


def test_letterbox_roundtrip():
    for (w, h) in [(1280, 720), (640, 480), (300, 900), (640, 640)]:
        img = np.zeros((h, w, 3), np.uint8)
        lb, r, px, py = letterbox(img)
        assert lb.shape == (640, 640, 3)
        # a box in original coords -> letterbox -> back
        box = np.array([[w * 0.1, h * 0.2, w * 0.7, h * 0.9]], np.float32)
        fwd = box.copy()
        fwd[:, [0, 2]] = fwd[:, [0, 2]] * r + px
        fwd[:, [1, 3]] = fwd[:, [1, 3]] * r + py
        back = unletterbox(fwd, r, px, py, w, h)
        assert np.allclose(back, box, atol=1e-3)


def test_unletterbox_clips():
    b = unletterbox([[-50, -50, 900, 900]], 1.0, 0, 0, 640, 480)
    assert b[0].tolist() == [0, 0, 640, 480]


def test_tensor():
    t = to_tensor(np.full((640, 640, 3), 255, np.uint8))
    assert t.shape == (1, 3, 640, 640) and t.dtype == np.float32 and t.max() == 1.0


def test_decode_end2end_conf_filter():
    o = np.zeros((1, 300, 6), np.float32)
    o[0, 0] = [10, 20, 110, 220, 0.9, 5]
    o[0, 1] = [0, 0, 50, 50, 0.2, 0]
    b, s, c = decode(o, 0.35)
    assert len(b) == 1 and c[0] == 5 and abs(s[0] - 0.9) < 1e-6 and b[0].tolist() == [10, 20, 110, 220]


def test_decode_raw_nms():
    a = np.zeros((84, 8400), np.float32)
    for i, (cx, conf) in enumerate([(100, 0.9), (102, 0.8)]):  # duplicates -> NMS
        a[:4, i] = [cx, 100, 50, 80]
        a[4 + 2, i] = conf
    a[:4, 5] = [400, 300, 40, 40]
    a[4 + 7, 5] = 0.6
    b, s, c = decode(a[None], 0.35)
    assert len(b) == 2 and sorted(c.tolist()) == [2, 7]


# ---- segmentation: mask -> polygon ----
import cv2
import app.detector as D


def _proto_from_gt(gt, r, px, py, size=640, stride=4):
    """Prototype-resolution logit map (+8 inside / -8 outside) of a ground-truth mask given in original px."""
    n = size // stride
    c = (np.arange(n) + 0.5) * stride
    lx = np.clip(np.round((c - px) / r - 0.5).astype(int), 0, gt.shape[1] - 1)
    ly = np.clip(np.round((c - py) / r - 0.5).astype(int), 0, gt.shape[0] - 1)
    inside = gt[np.ix_(ly, lx)] > 0
    valid = ((c[None, :] >= px) & (c[None, :] < px + gt.shape[1] * r) &
             (c[:, None] >= py) & (c[:, None] < py + gt.shape[0] * r))
    return np.where(inside & valid, 8.0, -8.0).astype(np.float32)


def _iou(poly, gt):
    m = np.zeros_like(gt)
    cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
    a, b = m > 0, gt > 0
    return (a & b).sum() / max(1, (a | b).sum())


def _scene(w, h, shape):
    gt = np.zeros((h, w), np.uint8)
    if shape == "circle":
        cv2.circle(gt, (w // 2, h // 2), min(w, h) // 3, 1, -1)
    else:  # rotated rectangle
        box = cv2.boxPoints(((w * 0.55, h * 0.45), (w * 0.4, h * 0.2), 30))
        cv2.fillPoly(gt, [np.round(box).astype(np.int32)], 1)
    ys, xs = np.nonzero(gt)
    bbox = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], np.float32)
    _, r, px, py = letterbox(np.zeros((h, w, 3), np.uint8))
    return gt, bbox, r, px, py


def test_mask_to_polygon_matches_ground_truth_letterboxed():
    for (w, h) in [(800, 450), (450, 800), (1280, 720)]:
        for shape in ("circle", "rect"):
            gt, bbox, r, px, py = _scene(w, h, shape)
            protos = np.zeros((32, 160, 160), np.float32)
            protos[0] = _proto_from_gt(gt, r, px, py)
            polys = D.masks_to_polys(np.eye(32, dtype=np.float32)[:1], protos, bbox, r, px, py)
            p = polys[0]
            assert p is not None and 3 <= len(p) <= D.MAX_POINTS
            a = np.array(p)
            # original-image pixel space, not letterbox/proto space
            assert a[:, 0].min() >= 0 and a[:, 0].max() <= w and a[:, 1].min() >= 0 and a[:, 1].max() <= h
            assert _iou(p, gt) > 0.9, (w, h, shape, _iou(p, gt))


def test_mask_is_cropped_to_box():
    gt, bbox, r, px, py = _scene(800, 450, "circle")
    protos = np.zeros((32, 160, 160), np.float32)
    protos[0] = _proto_from_gt(gt, r, px, py)
    protos[0] = np.maximum(protos[0], _proto_from_gt(gt[:, ::-1].copy(), r, px, py))  # mirrored blob = "neighbour"
    tight = bbox.copy()
    p = D.masks_to_polys(np.eye(32, dtype=np.float32)[:1], protos, tight, r, px, py)[0]
    a = np.array(p)
    assert a[:, 0].min() >= tight[0, 0] - 1 and a[:, 0].max() <= tight[0, 2] + 1


def test_poly_point_cap():
    h, w = 450, 800
    gt = np.zeros((h, w), np.uint8)
    t = np.linspace(0, 2 * np.pi, 2000)
    rad = 150 + 12 * np.sin(40 * t)  # very wiggly boundary
    pts = np.stack([w / 2 + rad * np.cos(t), h / 2 + rad * np.sin(t)], 1).astype(np.int32)
    cv2.fillPoly(gt, [pts], 1)
    ys, xs = np.nonzero(gt)
    bbox = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], np.float32)
    _, r, px, py = letterbox(np.zeros((h, w, 3), np.uint8))
    protos = np.zeros((32, 160, 160), np.float32)
    protos[0] = _proto_from_gt(gt, r, px, py)
    p = D.mask_to_poly(protos[0], bbox[0], r, px, py, max_points=30)
    assert p is not None and len(p) <= 30


def _fake_detector(outs):
    det = D.Detector.__new__(D.Detector)
    det.names = {i: str(i) for i in range(80)}
    det.run = lambda x: outs
    return det


def _seg_outputs(classes):
    o = np.zeros((1, 300, 38), np.float32)
    for i, c in enumerate(classes):
        x = 20 + 55 * (i % 10)
        o[0, i, :6] = [x, 200, x + 50, 300, 0.9 - 0.005 * i, c]
        o[0, i, 6] = 1.0
    protos = np.full((1, 32, 160, 160), -8.0, np.float32)
    protos[0, 0] = 8.0
    return [o, protos]


def test_exclusion_happens_before_mask_computation(monkeypatch):
    seen = []
    real = D.masks_to_polys
    monkeypatch.setattr(D, "masks_to_polys", lambda c, p, b, *a: seen.append(len(c)) or real(c, p, b, *a))
    det = _fake_detector(_seg_outputs([0, 0, 5, 0, 2]))
    w, h, ms, dets = det.detect(np.zeros((640, 640, 3), np.uint8), 0.35, exclude={0})
    assert seen == [2]  # only the two non-person detections were masked
    assert sorted(d["cls"] for d in dets) == [2, 5]
    assert all(d["poly"] and len(d["poly"]) >= 3 for d in dets)


def test_mask_count_cap_and_poly_null_for_rest():
    det = _fake_detector(_seg_outputs([5] * 60))
    _, _, _, dets = det.detect(np.zeros((640, 640, 3), np.uint8), 0.35, max_masks=40)
    assert len(dets) == 60 and sum(d["poly"] is not None for d in dets) == 40
    assert all(d["poly"] is None for d in dets[40:])


def test_box_only_model_gives_null_poly():
    o = np.zeros((1, 300, 6), np.float32)
    o[0, 0] = [10, 20, 110, 220, 0.9, 5]
    _, _, _, dets = _fake_detector([o]).detect(np.zeros((640, 640, 3), np.uint8), 0.35)
    assert dets[0]["poly"] is None
