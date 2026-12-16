"""Per-object confidence thresholds (app.thresholds): pure matching + sweep, no torch."""
import json

import pytest

from app import export, thresholds as T
from test_export import mk_model


def box(x, y, s=0.1):
    return [x, y, x + s, y + s]


def imgs_one_class(n, preds_fn):
    """n validation images, one ground-truth object of class 0 each at (0.1*i % 0.8, 0.2); preds_fn(i, gt_box) -> preds."""
    out = []
    for i in range(n):
        g = box((0.07 * i) % 0.8, 0.2)
        out.append({"gt": [(0, g)], "pred": preds_fn(i, g)})
    return out


def test_box_iou():
    assert T.box_iou([0, 0, 1, 1], [0, 0, 1, 1]) == 1
    assert T.box_iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0
    assert abs(T.box_iou([0, 0, 2, 1], [1, 0, 3, 1]) - 1 / 3) < 1e-9


def test_perfect_detections_pick_plateau_midpoint():
    ims = imgs_one_class(10, lambda i, g: [(0, 0.97, g)])
    thr, info = T.compute_thresholds(ims, ["pen"])
    c = info["classes"]["pen"]
    # F1 = 1 for every threshold 0.05..0.95 -> plateau [0.05, 0.95] -> midpoint 0.50 (V5 took the top: 0.90)
    assert thr == {"pen": 0.5} and c["status"] == "ok" and c["f1"] == 1 and c["precision"] == 1 and c["recall"] == 1
    assert c["plateau"] == [0.05, 0.95] and c["capped"] is False
    assert c["val_instances"] == 10 and info["basis"] == "validation_session" and "midpoint" in info["method"]


def test_false_positives_below_true_positives_raise_threshold():
    # every image: a true detection at 0.6 and a false one (elsewhere) at 0.3 -> F1 = 1 for t in (0.30, 0.60]
    # -> plateau [0.31, 0.60] -> midpoint 0.45 (0.455 -> the lower grid point)
    ims = imgs_one_class(10, lambda i, g: [(0, 0.6, g), (0, 0.3, box(0.85, 0.85))])
    thr, info = T.compute_thresholds(ims, ["pen"])
    assert thr["pen"] == 0.45
    c = info["classes"]["pen"]
    assert c["precision"] == 1 and c["recall"] == 1 and c["plateau"] == [0.31, 0.6] and not c["capped"]


def test_overlapping_duplicates_count_as_false_positives():
    # true box at 0.8 + a duplicate (same box) at 0.5: greedy matching gives the GT to 0.8, the duplicate is a FP
    ims = imgs_one_class(10, lambda i, g: [(0, 0.8, g), (0, 0.5, g)])
    scores, tp, n = T.match_class(ims, 0)
    assert n == 10 and sum(tp) == 10 and len(tp) == 20
    assert all(h for s, h in zip(scores, tp) if s == 0.8) and not any(h for s, h in zip(scores, tp) if s == 0.5)
    thr, info = T.compute_thresholds(ims, ["pen"])
    # plateau (0.50, 0.80] = [0.51, 0.80] -> midpoint 0.65 -> capped at 0.60
    assert thr["pen"] == 0.6 and info["classes"]["pen"]["plateau"] == [0.51, 0.8] and info["classes"]["pen"]["capped"] is True


def test_low_iou_is_not_a_match_and_other_class_never_matches():
    ims = [{"gt": [(0, [0, 0, 0.2, 0.2])], "pred": [(0, 0.9, [0.15, 0.15, 0.35, 0.35]), (1, 0.9, [0, 0, 0.2, 0.2])]}]
    s0, tp0, n0 = T.match_class(ims, 0)
    s1, tp1, n1 = T.match_class(ims, 1)
    assert tp0 == [False] and n0 == 1 and tp1 == [False] and n1 == 0


def test_recall_tradeoff_picks_f1_optimum():
    # 10 GT; detections of 6 of them at 0.9, the other 4 at 0.2; plus 1 FP at 0.5
    def preds(i, g):
        p = [(0, 0.9 if i < 6 else 0.2, g)]
        if i == 0:
            p.append((0, 0.5, box(0.9, 0.9, 0.05)))
        return p
    thr, info = T.compute_thresholds(imgs_one_class(10, preds), ["pen"])
    # t<=0.2: P=10/11 R=1 F1=.952 ; 0.2<t<=0.5: P=6/7 R=.6 ; t>0.5: P=1 R=.6 F1=.75 -> plateau [0.05, 0.20]
    # -> midpoint 0.12 -> floor 0.15 (still on the plateau: recall 1)
    assert thr["pen"] == 0.15 and info["classes"]["pen"]["recall"] == 1 and info["classes"]["pen"]["plateau"] == [0.05, 0.2]


def test_clamp_low_end():
    # recall only reached at very low scores -> plateau [0.05, 0.08] -> 0.06 -> floor 0.15 (metrics reported at 0.15)
    ims = imgs_one_class(10, lambda i, g: [(0, 0.08, g)])
    thr, info = T.compute_thresholds(ims, ["pen"])
    assert thr["pen"] == 0.15 and info["classes"]["pen"]["recall"] == 0 and info["classes"]["pen"]["status"] == "ok"


def test_no_detections_uses_default():
    thr, info = T.compute_thresholds(imgs_one_class(12, lambda i, g: []), ["pen"])
    assert thr["pen"] == T.DEFAULT and info["classes"]["pen"]["status"] == "no_detections"
    assert info["classes"]["pen"]["plateau"] is None and info["classes"]["pen"]["capped"] is False


def test_not_enough_data_uses_default_per_class():
    ims = imgs_one_class(10, lambda i, g: [(0, 0.97, g)])
    ims += [{"gt": [(1, box(0.5, 0.5))], "pred": [(1, 0.99, box(0.5, 0.5))]} for _ in range(7)]       # 7 < 8 instances
    thr, info = T.compute_thresholds(ims, ["pen", "mouse"], "held_out_frames", {"pen": "validation_session", "mouse": "held_out_frames"})
    assert thr == {"pen": 0.5, "mouse": 0.35}
    m = info["classes"]["mouse"]
    assert m["status"] == "not_enough_data" and m["val_instances"] == 7 and m["basis"] == "held_out_frames"
    assert info["basis"] == "held_out_frames" and info["val_images"] == 17


def test_label_boxes_polygons_and_boxes():
    got = T.label_boxes("0 0.1 0.2 0.3 0.2 0.3 0.6\n1 0.5 0.5 0.2 0.4\n\nbad line\n2 nan 0 0 0 0 0\n")
    assert got == [(0, [0.1, 0.2, 0.3, 0.6]), (1, [0.4, 0.3, 0.6, 0.7])]


def test_val_ground_truth_and_basis(tmp_path):
    (tmp_path / "images" / "val").mkdir(parents=True)
    (tmp_path / "labels" / "val").mkdir(parents=True)
    (tmp_path / "images" / "val" / "c0_v_000001.jpg").write_bytes(b"x")
    (tmp_path / "images" / "val" / "bg.jpg").write_bytes(b"x")
    (tmp_path / "labels" / "val" / "c0_v_000001.txt").write_text("0 0.1 0.1 0.3 0.1 0.3 0.4")
    gt = T.val_ground_truth(tmp_path)
    assert gt == {"bg": [], "c0_v_000001": [(0, [0.1, 0.1, 0.3, 0.4])]}
    assert T.basis_of({"val_basis": {"a": "validation_session", "b": "validation_session"}}, ["a", "b"])[0] == "validation_session"
    assert T.basis_of({"val_basis": {"a": "validation_session", "b": "held_out_frames"}}, ["a", "b"]) == \
        ("held_out_frames", {"a": "validation_session", "b": "held_out_frames"})
    # builds before V5: inferred from val_policy / fallback warning
    assert T.basis_of({"settings": {"val_policy": "time_blocks"}}, ["a"])[0] == "held_out_frames"
    assert T.basis_of({"settings": {"val_policy": "val_sessions"}, "warnings": ["WARNING: object 'a' has no usable val session; validation uses time blocks of the train session"]}, ["a"])[0] == "held_out_frames"
    assert T.basis_of({"settings": {"val_policy": "val_sessions"}, "warnings": []}, ["a"])[0] == "validation_session"


def test_worker_records_error_and_continues(monkeypatch):
    from app import worker
    def boom(*a, **k):
        raise RuntimeError("predict API changed")
    monkeypatch.setattr(T, "evaluate_model", boom)
    thr, info = worker.per_object_thresholds("best.pt", "ds", 480, ["pen"])
    assert thr == {} and "predict API changed" in info["error"]


def test_manifest_carries_optional_thresholds(cfg):
    info = {"basis": "held_out_frames", "classes": {"bottle": {"threshold": 0.52, "status": "ok"}}}
    mk_model(cfg, "m-thr", thresholds={"bottle": 0.52, "cup": 0.31, "ghost": 0.5, "bad": "x"}, threshold_info=info)
    man = export.manifest(cfg, "m-thr")
    assert man["thresholds"] == {"bottle": 0.52, "cup": 0.31} and man["threshold_info"] == info   # unknown classes dropped
    data, man2 = export.build_package(cfg, "m-thr")
    import io, zipfile
    z = json.loads(zipfile.ZipFile(io.BytesIO(data)).read("manifest.json"))
    assert z["thresholds"] == {"bottle": 0.52, "cup": 0.31}
    # models trained before V5 (or whose computation failed): no thresholds keys at all
    mk_model(cfg, "m-old")
    assert "thresholds" not in export.manifest(cfg, "m-old") and "threshold_info" not in export.manifest(cfg, "m-old")
    mk_model(cfg, "m-err", threshold_info={"error": "boom"})
    assert "thresholds" not in export.manifest(cfg, "m-err")


@pytest.mark.parametrize("names", [["a"], ["a", "b", "c"]])
def test_every_class_gets_a_threshold(names):
    thr, info = T.compute_thresholds([], names)
    assert set(thr) == set(names) and all(v == T.DEFAULT for v in thr.values())
    assert all(info["classes"][n]["status"] == "not_enough_data" for n in names)


def test_evaluate_model_glue_with_fake_ultralytics(tmp_path, monkeypatch):
    """The ultralytics call itself is unverified here (no torch); this checks the glue around it: file order, batching,
    Results.boxes.{xyxyn,conf,cls} conversion, empty results, basis from build.json."""
    import sys
    import types
    import numpy as np
    ds = tmp_path / "ds"
    (ds / "images" / "val").mkdir(parents=True)
    (ds / "labels" / "val").mkdir(parents=True)
    for i in range(20):
        (ds / "images" / "val" / f"c0_v_{i:06d}.jpg").write_bytes(b"x")
        (ds / "labels" / "val" / f"c0_v_{i:06d}.txt").write_text("0 0.2 0.2 0.4 0.2 0.4 0.5 0.2 0.5")
    (ds / "build.json").write_text(json.dumps({"val_basis": {"pen": "held_out_frames"}}))

    class T_:                                       # torch-tensor stand-in: .cpu().numpy()
        def __init__(self, a): self.a = np.asarray(a, np.float32)
        def cpu(self): return self
        def numpy(self): return self.a

    class Boxes:
        def __init__(self, rows): self.rows = rows
        def __len__(self): return len(self.rows)
        xyxyn = property(lambda s: T_([r[2] for r in s.rows]))
        conf = property(lambda s: T_([r[1] for r in s.rows]))
        cls = property(lambda s: T_([r[0] for r in s.rows]))

    calls = []

    class YOLO:
        def __init__(self, w): calls.append(("init", w))
        def predict(self, paths, **kw):
            calls.append(("predict", len(paths), kw["conf"], kw["imgsz"]))
            out = []
            for p in paths:
                i = int(p[-10:-4])
                rows = [] if i == 0 else [(0, 0.8, [0.2, 0.2, 0.4, 0.5]), (0, 0.3, [0.7, 0.7, 0.9, 0.9])]
                out.append(types.SimpleNamespace(boxes=Boxes(rows) if rows else None))
            return out

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=YOLO))
    thr, info = T.evaluate_model("best.pt", ds, 480, ["pen"], batch=8)
    assert calls[0] == ("init", "best.pt") and [c[1] for c in calls[1:]] == [8, 8, 4] and calls[1][2:] == (0.05, 480)
    c = info["classes"]["pen"]
    # 0.8 true + 0.3 false per image: plateau [0.31, 0.80] -> midpoint 0.55
    assert thr == {"pen": 0.55} and c["val_instances"] == 20 and c["recall"] == 0.95 and c["precision"] == 1
    assert info["basis"] == "held_out_frames" and c["basis"] == "held_out_frames" and info["val_images"] == 20


def test_plateau_high_scores_capped_like_v5_pen():
    """The V5 VM result: F1 = 1 over a wide high plateau gave Pen 0.78. Here (true 0.97, a false positive at 0.69):
    plateau [0.70, 0.95] -> midpoint 0.82 -> capped at THRESH_MAX 0.60 (metrics at 0.60: the FP at 0.69 is still shown)."""
    ims = imgs_one_class(10, lambda i, g: [(0, 0.97, g), (0, 0.69, box(0.85, 0.85, 0.05))])
    thr, info = T.compute_thresholds(ims, ["pen"])
    c = info["classes"]["pen"]
    assert c["plateau"] == [0.7, 0.95] and c["capped"] is True and thr["pen"] == T.THRESH_MAX == 0.6
    assert c["recall"] == 1 and c["precision"] == 0.5 and c["status"] == "ok"   # the cap is deliberate: recall first


def test_plateau_tolerance_and_disjoint_runs():
    rows = lambda fs: [(round(0.05 + 0.01 * i, 2), 0, 0, f) for i, f in enumerate(fs)]
    # near-best = within 0.01 of the max: 0.895 counts, 0.88 does not
    assert T.plateau(rows([0.5, 0.895, 0.9, 0.9, 0.88, 0.5])) == (1, 3, 0.9)
    # two separate near-best runs, both holding a best point: the wider wins (not the midpoint of the whole span,
    # which would fall into the dip at index 3)
    assert T.plateau(rows([0.9, 0.9, 0.5, 0.5, 0.9, 0.9, 0.9, 0.2]))[:2] == (4, 6)
    # equal widths -> the lower run
    assert T.plateau(rows([0.9, 0.9, 0.2, 0.9, 0.9]))[:2] == (0, 1)
    # a near-best run WITHOUT a best point never wins, however wide
    assert T.plateau(rows([0.895, 0.895, 0.895, 0.895, 0.2, 0.9, 0.2]))[:2] == (5, 5)
    # single best point at the top of the grid: plateau of width 1, midpoint = that point
    assert T.plateau(rows([0.1] * 90 + [0.8])) == (90, 90, 0.8)


def test_narrow_plateau_midpoint_low_threshold():
    # true detections 0.40..0.49 (one per image), false positives at 0.30: F1 = 1 only for t in (0.30, 0.40]
    ims = imgs_one_class(10, lambda i, g: [(0, 0.40 + 0.01 * i, g), (0, 0.30, box(0.85, 0.85, 0.05))])
    thr, info = T.compute_thresholds(ims, ["pen"])
    c = info["classes"]["pen"]
    assert c["plateau"] == [0.31, 0.4] and thr["pen"] == 0.35 and c["f1"] == 1 and not c["capped"]


def test_min_instances_boundary():
    thr7, i7 = T.compute_thresholds(imgs_one_class(7, lambda i, g: [(0, 0.9, g)]), ["pen"])
    thr8, i8 = T.compute_thresholds(imgs_one_class(8, lambda i, g: [(0, 0.9, g)]), ["pen"])
    assert thr7["pen"] == T.DEFAULT and i7["classes"]["pen"]["status"] == "not_enough_data" and i7["classes"]["pen"]["plateau"] is None
    # F1 = 1 for t <= 0.90 -> plateau [0.05, 0.90] -> midpoint 0.47
    assert thr8["pen"] == 0.47 and i8["classes"]["pen"]["status"] == "ok"
