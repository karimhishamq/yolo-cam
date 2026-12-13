import numpy as np

from imgs import ellipse_poly
from app.teach import geom
from app.teach.propagate import finalize_labels, plan_segments
from app.teach.util import read_json


def test_mask_to_polygon_simplified_and_scaled():
    m = np.zeros((100, 200), np.uint8)
    import cv2
    cv2.ellipse(m, (100, 50), (40, 25), 0, 0, 360, 1, -1)
    poly, info = geom.mask_to_polygon(m, 2.0, 2.0)
    assert 8 <= len(poly) <= geom.MAX_PTS
    assert abs(info["area"] - m.sum() * 4) / (m.sum() * 4) < 0.05
    bb = info["bbox"]
    assert abs(bb[0] - 120) < 4 and abs(bb[2] - 280) < 4 and not info["multi_blob"]


def test_multi_blob_largest_kept_and_empty():
    import cv2
    m = np.zeros((100, 200), np.uint8)
    cv2.rectangle(m, (10, 10), (80, 80), 1, -1)
    cv2.rectangle(m, (120, 20), (170, 70), 1, -1)
    poly, info = geom.mask_to_polygon(m)
    assert info["multi_blob"] and info["bbox"][2] < 100
    assert geom.mask_to_polygon(np.zeros((10, 10)))[0] is None


def test_point_cap():
    a = np.linspace(0, 2 * np.pi, 800)
    cnt = np.stack([300 + 200 * np.cos(a) + np.sin(a * 17) * 6, 300 + 200 * np.sin(a)], 1).astype(np.int32).reshape(-1, 1, 2)
    assert len(geom.simplify(cnt, 50)) <= 50


def _item(fid, cx, r, seed=False, W=640, H=480):
    poly = ellipse_poly(cx, 240, r, r)
    return {"fid": fid, "polygon": poly, "bbox": geom.poly_bbox(poly), "area": geom.poly_area(poly), "is_seed": seed, "flags": []}


def test_flags():
    items = [_item("0", 100, 40, True), _item("1", 110, 42), _item("2", 120, 110),      # area jump (2.7x radius^2 > 2.5)
             _item("3", 400, 40),                                                       # bbox jump
             _item("4", 5, 30)]                                                          # touches edge
    items.append({"fid": "5", "polygon": None, "bbox": None, "area": 0.0, "is_seed": False, "flags": []})
    geom.compute_flags(items, 640, 480)
    f = {i["fid"]: set(i["flags"]) for i in items}
    assert f["0"] == set() and f["1"] == set()
    assert "area_jump" in f["2"] and "bbox_jump" in f["3"] and "edge_touch" in f["4"] and f["5"] == {"lost"}
    assert geom.default_status(["lost"]) == "rejected" and geom.default_status(["area_jump", "edge_touch"]) == "auto"


def test_low_iou_and_too_large_and_tiny():
    w = geom.poly_area  # shape change with same bbox: thin cross vs full ellipse
    sq = [[250, 190], [350, 190], [350, 290], [250, 290]]
    a = {"fid": "0", "polygon": sq, "bbox": geom.poly_bbox(sq), "area": geom.poly_area(sq), "is_seed": True, "flags": []}
    cross = [[250, 190], [350, 190], [350, 210], [270, 210], [270, 290], [250, 290]]       # L shape, same bbox
    b = {"fid": "1", "polygon": cross, "bbox": geom.poly_bbox(cross), "area": geom.poly_area(cross), "is_seed": False, "flags": []}
    big = _item("2", 300, 200)
    tiny = {"fid": "3", "polygon": [[10, 10], [14, 10], [14, 14]], "bbox": [10, 10, 14, 14], "area": 8.0, "is_seed": False, "flags": []}
    geom.compute_flags([a, b, big, tiny], 640, 480)
    assert "low_iou" in b["flags"]
    assert "too_large" in big["flags"] and "tiny" in tiny["flags"]
    assert geom.default_status(big["flags"]) == "auto" and geom.default_status(tiny["flags"]) == "rejected"


def test_validate_polygon():
    import pytest
    assert geom.validate_polygon([[0, 0], [50, 0], [50, 50]], 100, 100)
    with pytest.raises(ValueError):
        geom.validate_polygon([[0, 0], [1, 0]], 100, 100)
    with pytest.raises(ValueError):
        geom.validate_polygon([[0, 0], [1, 0], [2, 0]], 100, 100)


def test_plan_segments():
    assert plan_segments(10, [3]) == [(3, [3, 4, 5, 6, 7, 8, 9]), (3, [3, 2, 1, 0])]
    segs = plan_segments(10, [2, 8])
    cover = sorted({i for _, ix in segs for i in ix})
    assert cover == list(range(10))
    assert plan_segments(10, [0], "forward") == [(0, list(range(10)))]
    assert plan_segments(10, [9], "both")[1][1][0] == 9


def test_finalize_labels_status_and_manual_kept(tmp_path):
    order = ["a", "b", "c"]
    res = {"a": {"polygon": ellipse_poly(100, 100, 30, 30), "area": 2800.0, "bbox": [70, 70, 130, 130]},
           "b": {"polygon": None, "area": 0.0, "bbox": None},
           "c": {"polygon": ellipse_poly(110, 100, 30, 30), "area": 2800.0, "bbox": [80, 70, 140, 130], "multi_blob": True}}
    (tmp_path / "labels").mkdir()
    s = finalize_labels(tmp_path, order, res, {"a"}, 640, 480)
    la, lb, lc = (read_json(tmp_path / "labels" / f"{k}.json") for k in order)
    assert la["seed"] and la["status"] == "auto" and lb["status"] == "rejected" and "lost" in lb["flags"]
    assert lc["status"] == "auto" and "multi_blob" in lc["flags"]
    lb["status"], lb["manual"] = "accepted", True
    from app.teach.util import write_json_atomic
    write_json_atomic(tmp_path / "labels" / "b.json", lb)
    s2 = finalize_labels(tmp_path, order, res, {"a"}, 640, 480)
    assert read_json(tmp_path / "labels" / "b.json")["status"] == "accepted" and s2["kept_manual"] == 1
