"""Held-out TEST split (V6): dataset build (app.dsbuild), validator counts, final evaluation (app.thresholds.evaluate_test)
and the worker's fail-safe. No torch: the ultralytics call is faked like in test_thresholds."""
import hashlib
import json
import sys
import types

import cv2
import numpy as np
import pytest
import yaml

from imgs import ellipse_poly, frame, jpeg
from app import dsbuild, export, geom
from app import thresholds as T
from app.dataset import list_datasets, validate_dataset
from app.util import write_json_atomic
from test_augment import make_object
from test_export import mk_model

AUG = {"copy_paste_per_image": 2, "bg_only_fraction": 0.1}


def build(cfg, did, objs, test_split=None, seed=11, **extra):
    p = {"object_ids": objs, "name": "t", "dataset_id": did, "imgsz": 320, "seed": seed, "augmentation": dict(AUG), **extra}
    if test_split is not None:
        p["test_split"] = test_split
    return dsbuild.run_build(cfg, p, lambda *a: None)


def split_digest(d, split):
    h = hashlib.sha256()
    for sub in ("images", "labels"):
        for p in sorted((d / sub / split).glob("*")):
            h.update(p.name.encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def fids(d, split, prefix):
    return {p.stem.split("_")[-1] for p in (d / "images" / split).glob(f"{prefix}*.jpg")}


def add_session(cfg, oid, dirname, role, n, base_seed, bg):
    """Extra recording session (objects from submissions have at most two; the build accepts more)."""
    sd = cfg.objects / oid / "sessions" / dirname
    (sd / "selected").mkdir(parents=True)
    (sd / "labels").mkdir()
    write_json_atomic(sd / "session.json", {"id": dirname, "role": role, "state": "finished", "frames": n})
    for i in range(n):
        fid = f"{i:06d}"
        cx = 60 + int(200 * i / n)
        (sd / "selected" / f"{fid}.jpg").write_bytes(jpeg(frame(base_seed + i, obj=(cx, 120), ax=35, ay=55, bg=bg)))
        poly = ellipse_poly(cx, 120, 35, 55)
        write_json_atomic(sd / "labels" / f"{fid}.json", {"fid": fid, "polygon": poly, "bbox": geom.poly_bbox(poly),
                                                          "area": geom.poly_area(poly), "status": "auto", "flags": [], "w": 320, "h": 240})
    return sd


# ---------------- options + pure split ----------------
@pytest.mark.parametrize("v,want", [(None, True), (True, True), (False, False), (0, False), (1, True), ("false", False),
                                    ("off", False), ("true", True), ("junk", True), (7, True), ([], True)])
def test_norm_test_split_defaults(v, want):
    assert dsbuild.norm_test_split(v) is want


def test_split_test_block_gap_and_too_few():
    items = list(range(40))
    tr, te = dsbuild.split_test_block(items)
    assert te == [6, 7, 8, 9, 10]                                       # 12 % of 40 -> 5 (MIN_TEST), from 15 % of the clip
    assert tr == [0, 1, 2] + list(range(14, 40))                        # GAP=3 dropped on both sides
    assert all(abs(a - b) > dsbuild.GAP for a in tr for b in te)
    tr, te = dsbuild.split_test_block(list(range(100)))
    assert len(te) == 12 and te[0] == 15 and not set(tr) & set(range(12, 30))
    assert dsbuild.split_test_block(list(range(24))) == (list(range(24)), [])   # 5 > 20 % of 24 -> too few
    assert len(dsbuild.split_test_block(list(range(25)))[1]) == 5
    assert dsbuild.split_test_block([]) == ([], [])


# ---------------- dataset build ----------------
def test_too_few_frames_no_test_and_byte_identical(cfg):
    oa, _ = make_object(cfg, "cup", n=12)
    b0 = build(cfg, "f0", [oa], test_split=False)
    b1 = build(cfg, "f1", [oa])                                         # default on, but 11 train frames -> too_few
    assert b0["settings"]["test_split"] is False and b0["test_basis"] == {"cup": "off"} and b0["test_images"] == 0
    assert b1["settings"]["test_split"] is True and b1["test_basis"] == {"cup": "too_few"} and b1["test_images"] == 0
    assert not (cfg.datasets / "f1" / "images" / "test").exists()
    assert dsbuild.dataset_digest(cfg.datasets / "f0") == dsbuild.dataset_digest(cfg.datasets / "f1")
    assert "test" not in validate_dataset(cfg.datasets / "f0")["counts"]["per_class"]["cup"]


def test_time_block_test_split_real_frames_no_leakage(cfg):
    oa, sa = make_object(cfg, "bottle", n=40)
    b0 = build(cfg, "n0", [oa], test_split=False)
    b = build(cfg, "t1", [oa], test_split=True)
    d, d0 = cfg.datasets / "t1", cfg.datasets / "n0"
    assert b["test_basis"] == {"bottle": "time_block"} and b["test_images"] == 5 and b["counts"]["test_images"] == 5
    assert b["counts"]["per_class"]["bottle"]["test"] == 5
    rep = validate_dataset(d)
    assert rep["ok"], rep["errors"]
    assert rep["counts"]["test_images"] == 5 and rep["counts"]["per_class"]["bottle"]["test"] == 5
    # Ultralytics never sees the test split
    y = yaml.safe_load((d / "data.yaml").read_text())
    assert "test" not in y and y["train"] == "images/train" and y["val"] == "images/val"
    # train / val / test frames are disjoint; gap frames around the test block are in no split
    tr, va, te = fids(d, "train", "c0_t_"), fids(d, "val", "c0_v_"), fids(d, "test", "c0_x_")
    assert te == {f"{i:06d}" for i in range(6, 11)} and not (tr & te) and va == fids(d0, "val", "c0_v_")
    assert all(abs(int(t) - int(x)) > dsbuild.GAP for t in tr for x in te)
    # dropped from train = the test block + 3 frames on each side (frame 3 is a rejected label, so positions != fids)
    assert fids(d0, "train", "c0_t_") - tr == te | {"000002", "000004", "000005", "000011", "000012", "000013"}
    # validation is untouched by the test split (it picks the best epoch and thresholds exactly as before)
    assert split_digest(d, "val") == split_digest(d0, "val")
    # test images are the real frames, only scaled + written like validation frames (no augmentation)
    for x in sorted(te):
        src = cv2.imread(str(cfg.objects / oa / "sessions" / sa["train"] / "selected" / f"{x}.jpg"))
        ok, buf = cv2.imencode(".jpg", src, [cv2.IMWRITE_JPEG_QUALITY, 92])
        assert (d / "images" / "test" / f"c0_x_{x}.jpg").read_bytes() == buf.tobytes()
        assert (d / "labels" / "test" / f"c0_x_{x}.txt").read_text().startswith("0 ")
    assert {p.name[:2] for p in (d / "images" / "test").glob("*.jpg")} == {"c0"}
    # test frames are no copy-paste source: every composite comes from a remaining train frame
    c = b["counts"]
    assert c["original_train_images"] == len(tr) == 39 - 5 - 6 and c["augmented_images"] + c["augmented_skipped"] == len(tr) * 2
    assert b["train_images"] < b0["train_images"] and b["val_images"] == b0["val_images"]
    # deterministic
    build(cfg, "t2", [oa], test_split=True)
    assert dsbuild.dataset_digest(cfg.datasets / "t2") == dsbuild.dataset_digest(d)


def test_separate_session_held_out_whole_recording(cfg):
    oa, sa = make_object(cfg, "mouse", n=12)
    # extra recordings; dir names sort before the originals, so the build still trains on / validates with those
    add_session(cfg, oa, "a-extra", "train", 8, 500, bg=(60, 60, 160))
    add_session(cfg, oa, "b-extra", "val", 7, 600, bg=(160, 60, 60))
    b0 = build(cfg, "s0", [oa], test_split=False)
    b = build(cfg, "s1", [oa])
    d, d0 = cfg.datasets / "s1", cfg.datasets / "s0"
    assert b["test_basis"] == {"mouse": "separate_session"} and b["test_images"] == 7    # validation-role recording preferred
    assert validate_dataset(d)["ok"]
    # nothing else changes: training and validation frames are those of the build without a test set
    assert split_digest(d, "train") == split_digest(d0, "train") and split_digest(d, "val") == split_digest(d0, "val")
    # test images are the b-extra frames (blue-ish background), not train/val frames
    for p in (d / "images" / "test").glob("*.jpg"):
        im = cv2.imread(str(p))
        assert im[5:30, 5:30, 0].mean() > im[5:30, 5:30, 2].mean() + 40


def test_separate_session_needs_min_instances_else_time_block(cfg):
    oa, _ = make_object(cfg, "pen", n=40)
    add_session(cfg, oa, "a-extra", "train", 4, 500, bg=(60, 60, 160))       # only 4 frames < MIN_TEST
    b = build(cfg, "m1", [oa])
    assert b["test_basis"] == {"pen": "time_block"} and b["test_images"] == 5


def test_two_objects_mixed_basis_and_list(cfg):
    oa, _ = make_object(cfg, "bottle", n=40)
    ob, _ = make_object(cfg, "cup", n=12, base_seed=300, color=(200, 60, 60))
    b = build(cfg, "x1", [oa, ob])
    assert b["test_basis"] == {"bottle": "time_block", "cup": "too_few"}
    assert {p.name[:2] for p in (cfg.datasets / "x1" / "images" / "test").glob("*.jpg")} == {"c0"}
    row = [r for r in list_datasets(cfg) if r["id"] == "x1"][0]
    assert row["test_images"] == 5 and row["val_images"] == b["val_images"]


def test_validator_checks_test_labels(tmp_path):
    from conftest import make_dataset
    make_dataset(tmp_path)
    (tmp_path / "images" / "test").mkdir(parents=True)
    (tmp_path / "labels" / "test").mkdir(parents=True)
    (tmp_path / "images" / "test" / "0.jpg").write_bytes(b"x")
    (tmp_path / "labels" / "test" / "0.txt").write_text("0 0.1 0.1 1.5 0.1 0.5 0.5")
    rep = validate_dataset(tmp_path)
    assert not rep["ok"] and any("test/0.txt" in e for e in rep["errors"])
    (tmp_path / "labels" / "test" / "0.txt").write_text("1 0.1 0.1 0.5 0.1 0.5 0.5")
    rep = validate_dataset(tmp_path)
    assert rep["ok"] and rep["counts"]["test_images"] == 1 and rep["counts"]["per_class"]["cup"]["test"] == 1


def test_build_api_test_split_param():
    from app.pipeline_api import BuildReq
    assert BuildReq(object_ids=["a"]).test_split is True
    assert BuildReq(object_ids=["a"], test_split=None).test_split is None        # route maps None -> True
    assert BuildReq(object_ids=["a"], test_split=False).test_split is False


# ---------------- final evaluation ----------------
def box(x, y, s=0.1):
    return [x, y, x + s, y + s]


def test_held_out_metrics_counts_at_class_threshold():
    ims = []
    for i in range(10):                     # pen (class 0): 10 objects; 8 found at 0.7, 2 only at 0.2; a false pen at 0.5
        g = box(0.05 * i, 0.2)
        ims.append({"gt": [(0, g)], "pred": [(0, 0.7 if i < 8 else 0.2, g)] + ([(0, 0.5, box(0.8, 0.8))] if i == 0 else [])})
    for i in range(6):                      # mouse (class 1): found, plus a pen false detection on a mouse frame
        g = box(0.1, 0.5)
        ims.append({"gt": [(1, g)], "pred": [(1, 0.9, g)] + ([(0, 0.95, box(0.6, 0.1))] if i == 0 else [])})
    per = T.held_out_metrics(ims, ["pen", "mouse", "cup"], {"pen": 0.45},
                             {"pen": "time_block", "mouse": "separate_session", "cup": "too_few"})
    assert per["pen"] == {"basis": "time_block", "status": "ok", "threshold": 0.45, "instances": 10, "found": 8,
                          "missed": 2, "false": 2, "precision": 0.8, "recall": 0.8}
    assert per["mouse"]["threshold"] == T.DEFAULT and per["mouse"]["found"] == 6 and per["mouse"]["false"] == 0
    assert per["mouse"]["recall"] == 1 and per["mouse"]["precision"] == 1
    assert per["cup"] == {"basis": "too_few", "status": "too_few"}
    # nothing predicted -> precision unknown, recall 0
    none = T.held_out_metrics([{"gt": [(0, box(0, 0))], "pred": []}] * 5, ["pen"], {}, {"pen": "time_block"})
    assert none["pen"]["precision"] is None and none["pen"]["recall"] == 0 and none["pen"]["missed"] == 5
    assert T.held_out_metrics([], ["pen"], {}, None)["pen"]["status"] == "off"


class _Arr:                                  # torch-tensor stand-in: .cpu().numpy()
    def __init__(self, a): self.a = np.asarray(a, np.float32)
    def cpu(self): return self
    def numpy(self): return self.a


class _Boxes:
    def __init__(self, rows): self.rows = rows
    def __len__(self): return len(self.rows)
    xyxyn = property(lambda s: _Arr([r[2] for r in s.rows]))
    conf = property(lambda s: _Arr([r[1] for r in s.rows]))
    cls = property(lambda s: _Arr([r[0] for r in s.rows]))


def _fake_ultralytics(monkeypatch, calls, rows_for):
    class YOLO:
        def __init__(self, w): calls.append(("init", w))
        def predict(self, paths, **kw):
            calls.append(("predict", [p.replace("\\", "/").split("/")[-2] for p in paths], kw["conf"]))
            return [types.SimpleNamespace(boxes=_Boxes(rows_for(p)) or None) for p in paths]
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=YOLO))


def _test_ds(tmp_path, n=6):
    ds = tmp_path / "ds"
    for sp in ("val", "test"):
        (ds / "images" / sp).mkdir(parents=True)
        (ds / "labels" / sp).mkdir(parents=True)
    for i in range(n):
        (ds / "images" / "test" / f"c0_x_{i:06d}.jpg").write_bytes(b"x")
        (ds / "labels" / "test" / f"c0_x_{i:06d}.txt").write_text("0 0.2 0.2 0.4 0.2 0.4 0.5 0.2 0.5")
    (ds / "build.json").write_text(json.dumps({"test_basis": {"pen": "separate_session", "cup": "too_few"}}))
    return ds


def test_evaluate_test_with_fake_ultralytics(tmp_path, monkeypatch):
    ds = _test_ds(tmp_path)
    calls = []
    # image 0: pen at 0.5 (below the 0.55 threshold -> missed); others: pen 0.9 + a false pen at 0.6 on image 1
    _fake_ultralytics(monkeypatch, calls, lambda p: [(0, 0.5 if p.endswith("0.jpg") else 0.9, [0.2, 0.2, 0.4, 0.5])]
                      + ([(0, 0.6, [0.7, 0.7, 0.9, 0.9])] if p.endswith("1.jpg") else []))
    info = T.evaluate_test("best.pt", ds, 480, ["pen", "cup"], {"pen": 0.55}, batch=4)
    assert calls[0] == ("init", "best.pt") and [c[1] for c in calls[1:]] == [["test"] * 4, ["test"] * 2]
    assert info["images"] == 6 and info["iou"] == 0.5 and "seconds" in info
    pen = info["classes"]["pen"]
    assert (pen["instances"], pen["found"], pen["missed"], pen["false"]) == (6, 5, 1, 1) and pen["basis"] == "separate_session"
    assert pen["threshold"] == 0.55 and pen["recall"] == round(5 / 6, 4) and pen["precision"] == round(5 / 6, 4)
    assert info["classes"]["cup"]["status"] == "too_few"


def test_evaluate_test_without_test_set_runs_no_prediction(tmp_path, monkeypatch):
    ds = tmp_path / "old"
    (ds / "images" / "val").mkdir(parents=True)
    (ds / "build.json").write_text(json.dumps({"val_basis": {"pen": "validation_session"}}))     # built before V6
    calls = []
    _fake_ultralytics(monkeypatch, calls, lambda p: [])
    info = T.evaluate_test("best.pt", ds, 480, ["pen"], {"pen": 0.4})
    assert calls == [] and info["images"] == 0 and info["classes"]["pen"] == {"basis": "off", "status": "off"}
    # test_basis says time_block but the folder is gone -> too_few, still no prediction
    (ds / "build.json").write_text(json.dumps({"test_basis": {"pen": "time_block"}}))
    assert T.evaluate_test("best.pt", ds, 480, ["pen"], {})["classes"]["pen"]["status"] == "too_few" and calls == []


def test_worker_held_out_test_is_fail_safe(monkeypatch, capsys):
    from app import worker
    seen = []

    def fake(best, ds, imgsz, names, thr):
        seen.append(thr)
        return {"images": 3, "classes": {}}
    monkeypatch.setattr(T, "evaluate_test", fake)
    assert worker.held_out_test("best.pt", "ds", 480, ["pen"], {"pen": 0.4}) == {"images": 3, "classes": {}}
    assert seen == [{"pen": 0.4}]

    def boom(*a, **k):
        raise RuntimeError("predict API changed")
    monkeypatch.setattr(T, "evaluate_test", boom)
    info = worker.held_out_test("best.pt", "ds", 480, ["pen"], {})
    assert set(info) == {"error"} and "predict API changed" in info["error"]
    assert "testing on held-out frames" in capsys.readouterr().out


def test_test_info_stays_out_of_the_package(cfg):
    ti = {"images": 6, "classes": {"bottle": {"status": "ok", "found": 5}}}
    mk_model(cfg, "m-test", thresholds={"bottle": 0.5}, test_info=ti)
    man = export.manifest(cfg, "m-test")
    assert "test_info" not in man and man["thresholds"] == {"bottle": 0.5}
    import io
    import zipfile
    data, _ = export.build_package(cfg, "m-test")
    assert "test_info" not in json.loads(zipfile.ZipFile(io.BytesIO(data)).read("manifest.json"))
