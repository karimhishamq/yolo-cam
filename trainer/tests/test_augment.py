import math

import cv2
import numpy as np
import pytest

from imgs import ellipse_poly, frame, jpeg
from app import augment, dsbuild, geom
from app.dataset import validate_dataset
import uuid
from app.util import read_json, write_json_atomic

AUG = {"scale_range": [0.6, 1.4], "rotate_deg": 15.0, "flip": True, "hsv": True, "blur_max": 1.0, "noise_max": 4.0,
       "jpeg_quality": [60, 90], "distractor_prob": 0.3}


def test_transform_polygon_matches_warped_mask():
    img = frame(1, obj=(160, 120), ax=40, ay=60)
    poly = ellipse_poly(160, 120, 40, 60)
    cut = augment.make_cutout(img, poly, erode_px=0, feather=0)
    for scale, ang, flip in ((0.7, 0, False), (1.3, 15, True), (1.0, -12, True)):
        rgb, alpha, mask, pt = augment.place(cut, (400, 300), scale, ang, flip, 200, 150)
        ref = geom.raster(pt, 400, 300)
        assert geom.iou(mask, ref) > 0.93, (scale, ang, flip)
        # mask centroid is where we asked for it
        ys, xs = np.where(mask)
        assert abs(xs.mean() - 200) < 6 and abs(ys.mean() - 150) < 6
    # scale really scales area
    _, _, m1, p1 = augment.place(cut, (400, 300), 0.5, 0, False, 200, 150)
    _, _, m2, p2 = augment.place(cut, (400, 300), 1.0, 0, False, 200, 150)
    assert abs(geom.poly_area(p2) / geom.poly_area(p1) - 4) < 0.05


def test_flip_mirrors_asymmetric_shape():
    poly = [[10, 10], [90, 10], [90, 30], [30, 30], [30, 90], [10, 90]]            # L shape
    img = np.full((100, 100, 3), 120, np.uint8)
    cut = augment.make_cutout(img, poly, erode_px=0, feather=0, margin=0)
    _, _, m0, _ = augment.place(cut, (100, 100), 1, 0, False, 50, 50)
    _, _, m1, _ = augment.place(cut, (100, 100), 1, 0, True, 50, 50)
    assert geom.iou(m1[:, ::-1], m0) > 0.9 and geom.iou(m1, m0) < 0.6


def _compose(seed, n_cuts=1):
    img = frame(2, obj=(160, 120), ax=40, ay=60)
    cut = augment.make_cutout(img, ellipse_poly(160, 120, 40, 60))
    bg = augment.synthetic_bg(np.random.default_rng(seed), 320, 240)
    return augment.compose(bg, [{"cls": 0, "cut": cut}] * n_cuts, np.random.default_rng(seed), AUG, bg_pool=[bg])


def test_compose_labels_follow_visible_pixels_and_are_deterministic():
    r1, r2 = _compose(5), _compose(5)
    assert r1 is not None
    assert np.array_equal(r1[0], r2[0]) and r1[1] == r2[1]
    out, labels, _ = r1
    assert len(labels) == 1 and 3 <= len(labels[0][1]) <= 100
    # pixels that differ from the background (= the pasted object) lie inside the labelled polygon, and the polygon is mostly object
    bg = augment.synthetic_bg(np.random.default_rng(5), 320, 240)
    out0, lab0, _ = augment.compose(bg, [{"cls": 0, "cut": augment.make_cutout(frame(2, obj=(160, 120), ax=40, ay=60), ellipse_poly(160, 120, 40, 60))}],
                                    np.random.default_rng(5), {**AUG, "distractor_prob": 0.0})
    changed = np.abs(out0.astype(int) - bg.astype(int)).sum(2) > 60
    m0 = geom.raster(lab0[0][1], 320, 240) > 0
    assert changed.sum() > 500
    assert (changed & m0).sum() / changed.sum() > 0.85 and (changed & m0).sum() / m0.sum() > 0.7


def test_compose_two_objects_occlusion_updates_labels():
    r = _compose(7, n_cuts=2)
    if r is not None:
        _, labels, _ = r
        assert len(labels) == 2
        m = [geom.raster(p, 320, 240) for _, p in labels]
        assert (m[0] & m[1]).sum() <= 0.05 * min(m[0].sum(), m[1].sum()) + 20       # visible masks barely overlap


def test_clean_background_excludes_object():
    img = frame(3, obj=(60, 120), ax=30, ay=60, color=(0, 0, 255))
    b = augment.clean_background(img, ellipse_poly(60, 120, 30, 60), np.random.default_rng(1))
    assert b is not None and b.shape == img.shape
    red = (b[..., 2] > 200) & (b[..., 0] < 60)
    assert red.mean() < 0.002
    full = frame(3, obj=(160, 120), ax=150, ay=115, color=(0, 0, 255))
    assert augment.clean_background(full, ellipse_poly(160, 120, 150, 115), np.random.default_rng(1)) is None


def write_object(cfg, name, extra=None):
    """object.json + sessions/ as app.submissions writes them (objects only arrive as customer submissions now)."""
    oid = f"{name.lower()}-{uuid.uuid4().hex[:4]}"
    (cfg.objects / oid / "sessions").mkdir(parents=True)
    write_json_atomic(cfg.objects / oid / "object.json", {"id": oid, "name": name, "created": "2026-12-10T12:00:00Z", **(extra or {})})
    return oid


def write_session(cfg, oid, role):
    sid = f"{role}-{uuid.uuid4().hex[:4]}"
    sd = cfg.objects / oid / "sessions" / sid
    sd.mkdir(parents=True)
    write_json_atomic(sd / "session.json", {"id": sid, "role": role, "state": "finished", "frames": 0})
    return sid, sd


def make_object(cfg, name, n=12, val=True, base_seed=0, color=(30, 200, 240), extra=None):
    oid = write_object(cfg, name, extra)
    sids = {}
    for role in ("train", "val") if val else ("train",):
        s, sd = write_session(cfg, oid, role)
        (sd / "selected").mkdir()
        (sd / "labels").mkdir()
        idx = []
        for i in range(n):
            fid = f"{i:06d}"
            cx = 60 + int(200 * i / n)
            img = frame(base_seed + (50 if role == "val" else 0) + i, obj=(cx, 120), ax=35, ay=55, color=color,
                        bg=None if role == "train" else (90 + 5 * i, 140, 90))
            (sd / "selected" / f"{fid}.jpg").write_bytes(jpeg(img))
            idx.append({"fid": fid, "t_client_ms": i * 200, "w": 320, "h": 240})
            poly = ellipse_poly(cx, 120, 35, 55)
            write_json_atomic(sd / "labels" / f"{fid}.json", {"fid": fid, "polygon": poly, "bbox": geom.poly_bbox(poly), "area": geom.poly_area(poly),
                                                               "status": "rejected" if i == 3 else "auto", "flags": [], "seed": i == 0, "w": 320, "h": 240})
        write_json_atomic(sd / "selected" / "index.json", idx)
        sids[role] = s
    return oid, sids


def test_build_dataset_valid_no_leakage_deterministic(cfg):
    oa, sa = make_object(cfg, "bottle", base_seed=0)
    ob, sb = make_object(cfg, "cup", base_seed=300, color=(200, 60, 60))
    params = {"object_ids": [oa, ob], "name": "t", "dataset_id": "d1", "imgsz": 320, "seed": 11,
              "augmentation": {"copy_paste_per_image": 2, "bg_only_fraction": 0.1}}
    seen = []
    b = dsbuild.run_build(cfg, params, lambda d, t, p=None: seen.append((d, t)))
    d1 = cfg.datasets / "d1"
    rep = validate_dataset(d1)
    assert rep["ok"], rep["errors"]
    assert rep["names"] == ["bottle", "cup"]
    c = b["counts"]
    assert c["original_train_images"] == 22 and c["val_images"] == 22            # rejected frame 3 removed from each session
    assert c["train_background"] >= 4 and b["train_images"] == rep["counts"]["train_images"]
    assert sum(v["train_augmented"] for v in c["per_class"].values()) >= 40
    assert not b["warnings"] or all("WARNING" not in w for w in b["warnings"])
    assert (d1 / "contact.jpg").exists() and (d1 / "build_report.json").exists()
    assert seen[-1][0] == seen[-1][1]
    # val = only original frames of val sessions; train has no val-derived image (val frames have a distinct green background)
    assert all(p.name.startswith(("c0_v_", "c1_v_")) for p in (d1 / "images" / "val").glob("*.jpg"))
    assert not any("_v_" in p.name for p in (d1 / "images" / "train").glob("*.jpg"))
    val_imgs = [cv2.imread(str(p)) for p in (d1 / "images" / "val").glob("*.jpg")]
    greenish = np.mean([(im[..., 1].astype(int) - im[..., 2].astype(int)).mean() for im in val_imgs])
    tr_aug = [cv2.imread(str(p)) for p in (d1 / "images" / "train").glob("a*.jpg")]
    green_aug = np.mean([(im[..., 1].astype(int) - im[..., 2].astype(int)).mean() for im in tr_aug])
    assert green_aug < greenish - 10                                              # no val backgrounds in augmented train images
    # deterministic: same seed -> byte-identical dataset
    dig = dsbuild.dataset_digest(d1)
    dsbuild.run_build(cfg, {**params, "dataset_id": "d2"}, lambda *a: None)
    assert dsbuild.dataset_digest(cfg.datasets / "d2") == dig
    # different seed -> different images
    dsbuild.run_build(cfg, {**params, "dataset_id": "d3", "seed": 12}, lambda *a: None)
    assert dsbuild.dataset_digest(cfg.datasets / "d3") != dig


def test_time_block_fallback_warns_and_never_mixes(cfg):
    oa, _ = make_object(cfg, "bottle", n=30, val=False)
    b = dsbuild.run_build(cfg, {"object_ids": [oa], "name": "tb", "dataset_id": "tb1", "imgsz": 320, "seed": 1,
                                "augmentation": {"copy_paste_per_image": 1, "bg_only_fraction": 0}}, lambda *a: None)
    assert any(w.startswith("WARNING") and "time blocks" in w for w in b["warnings"])
    assert b["val_basis"] == {"bottle": "held_out_frames"}                         # per-object thresholds say "estimate"
    assert validate_dataset(cfg.datasets / "tb1")["ok"]
    d = cfg.datasets / "tb1"
    tr = {p.stem.split("_")[-1] for p in (d / "images/train").glob("c0_t_*.jpg")}
    va = {p.stem.split("_")[-1] for p in (d / "images/val").glob("c0_v_*.jpg")}
    assert tr and va and not (tr & va)
    ints = sorted(int(x) for x in va)
    assert all(abs(int(t) - v) > dsbuild.GAP for t in tr for v in ints)           # gap around held-out blocks


def test_split_time_blocks():
    fids = [f"{i:06d}" for i in range(40)]
    tr, va = dsbuild.split_time_blocks(fids)
    assert len(va) == 8 and not set(tr) & set(va)
    ints = sorted(int(v) for v in va)
    assert ints[-1] == 39 and len(tr) < 40 - 8                                     # gap frames dropped


def test_build_requires_labels(cfg):
    oid = write_object(cfg, "empty")
    write_session(cfg, oid, "train")
    with pytest.raises(ValueError):
        dsbuild.run_build(cfg, {"object_ids": [oid], "dataset_id": "x", "name": "x"})


# ---------------- realistic pasting (V5) ----------------
REAL = {**AUG, "realistic_paste": True, "shadow_prob": 0.35, "color_match": 0.6, "feather_px": 4.0}


def _scene(seed, aug, rng_fx_seed=99):
    img = frame(2, obj=(160, 120), ax=40, ay=60)
    cut = augment.make_cutout(img, ellipse_poly(160, 120, 40, 60))
    bg = augment.synthetic_bg(np.random.default_rng(seed), 320, 240)
    rng = np.random.default_rng(seed)
    res = augment.compose(bg, [{"cls": 0, "cut": cut}], rng, aug, bg_pool=[bg], rng_fx=np.random.default_rng(rng_fx_seed))
    return res, rng, bg


def test_norm_aug_realistic_defaults_and_clamping():
    a = dsbuild.norm_aug({})                                      # old saved settings: no new keys -> defaults
    assert a["realistic_paste"] is True and a["shadow_prob"] == 0.35 and a["color_match"] == 0.6 and a["feather_px"] == 4.0
    b = dsbuild.norm_aug({"realistic_paste": 0, "shadow_prob": 3, "color_match": -1, "feather_px": 99})
    assert b["realistic_paste"] is False and b["shadow_prob"] == 1.0 and b["color_match"] == 0.0 and b["feather_px"] == 8.0
    c = dsbuild.norm_aug({"shadow_prob": "x", "color_match": float("nan"), "feather_px": True})
    assert c["shadow_prob"] == 0.35 and c["color_match"] == 0.6 and c["feather_px"] == 4.0


def test_feather_alpha_has_soft_edges_scaled_by_width():
    m = np.zeros((80, 80), np.float32)
    m[20:60, 20:60] = 1
    a2, a4 = augment.feather_alpha(m, 2), augment.feather_alpha(m, 4)
    mid = lambda a: ((a > 0.05) & (a < 0.95)).sum()
    assert mid(m) == 0 and mid(a2) > 100 and mid(a4) > mid(a2)
    assert a4[40, 40] == pytest.approx(1, abs=1e-3) and a4[5, 5] == 0 and (a4[m == 0] == 0).all()   # never reaches outside
    assert (a4 <= m).all() and a4[40, 21] < a2[40, 21] < 1                                   # ramp grows inward with width
    assert 0.2 < a4[40, 20] < 0.6


def test_realistic_compose_keeps_labels_and_feathers_edges():
    off, _, _ = _scene(5, {**AUG, "distractor_prob": 0.0})
    on, _, _ = _scene(5, {**REAL, "distractor_prob": 0.0, "shadow_prob": 0.0, "color_match": 0.0})
    assert off is not None and on is not None
    assert len(off[1]) == len(on[1]) == 1 and np.array_equal(np.asarray(off[1][0][1]), np.asarray(on[1][0][1]))   # same label polygon
    # a white object on black: the feathered paste has more intermediate pixels around the outline
    img = np.zeros((240, 320, 3), np.uint8)
    cv2.ellipse(img, (160, 120), (40, 60), 0, 0, 360, (255, 255, 255), -1)
    cut = augment.make_cutout(img, ellipse_poly(160, 120, 40, 60))
    black = np.zeros((240, 320, 3), np.uint8)
    flat = {**AUG, "hsv": False, "rotate_deg": 0.0, "flip": False, "scale_range": [1.0, 1.0], "distractor_prob": 0.0}
    res = [augment.compose(black, [{"cls": 0, "cut": cut}], np.random.default_rng(1), {**flat, **r}, rng_fx=np.random.default_rng(2))
           for r in ({}, {"realistic_paste": True, "shadow_prob": 0.0, "color_match": 0.0, "feather_px": 4.0})]
    inter = [int(((im.max(2) > 10) & (im.max(2) < 200)).sum()) for im, _, _ in res]
    assert inter[1] > inter[0] * 1.15, inter
    assert res[0][1][0][1] == res[1][1][0][1]


def test_color_match_moves_stats_toward_background():
    obj = np.full((60, 60, 3), (40, 60, 220), np.uint8)                       # red object
    obj = np.clip(obj.astype(int) + np.random.default_rng(0).normal(0, 8, obj.shape), 0, 255).astype(np.uint8)
    mask = np.ones((60, 60), np.uint8)
    ref = np.full((80, 80, 3), (150, 140, 60), np.uint8)                      # dark-ish teal background
    lab = lambda x: cv2.cvtColor(x, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(float).mean(0)
    d0 = np.abs(lab(obj) - lab(ref)).sum()
    d1 = np.abs(lab(augment.match_colors(obj, mask, ref, 0.3)) - lab(ref)).sum()
    d2 = np.abs(lab(augment.match_colors(obj, mask, ref, 0.7)) - lab(ref)).sum()
    assert d2 < d1 < d0
    assert np.array_equal(augment.match_colors(obj, mask, ref, 0.0), obj)      # color_match 0 -> untouched


def test_shadow_darkens_only_near_the_object():
    H, W = 240, 320
    mask = np.zeros((H, W), bool)
    mask[80:140, 130:190] = True
    canvas = np.full((H, W, 3), 200.0, np.float32)
    sh = augment.cast_shadow(canvas, mask, np.random.default_rng(3), opacity=0.4)
    dark = canvas[..., 0] < 199.0
    assert dark.sum() > 500 and canvas.min() >= 200 * (1 - 0.4) - 1e-3
    ys, xs = np.nonzero(dark)
    size = np.sqrt(mask.sum())
    assert ys.min() > 80 - 0.5 * size and ys.max() < 140 + 0.6 * size and xs.min() > 130 - 0.6 * size and xs.max() < 190 + 0.6 * size
    assert (canvas[:20] == 200).all() and (canvas[:, :40] == 200).all()        # far away: untouched
    assert sh.max() <= 0.4 + 1e-6


def test_realistic_compose_is_deterministic():
    a, _, _ = _scene(8, REAL)
    b, _, _ = _scene(8, REAL)
    c, _, _ = _scene(8, REAL, rng_fx_seed=100)
    assert np.array_equal(a[0], b[0]) and a[1] == b[1]
    assert not np.array_equal(a[0], c[0]) and a[1] == c[1]                    # other realism draws, same placement/labels


def test_realistic_off_reproduces_previous_behaviour():
    # realistic_paste False == a pre-V5 augmentation dict (no new keys): same image, same labels, same rng consumption
    for seed in (3, 5, 9):
        a, ra, _ = _scene(seed, AUG)
        b, rb, _ = _scene(seed, {**AUG, "realistic_paste": False, "shadow_prob": 1.0, "color_match": 1.0, "feather_px": 8})
        assert (a is None and b is None) or (np.array_equal(a[0], b[0]) and a[1] == b[1])
        assert ra.random() == rb.random()


def test_build_realistic_changes_pixels_not_labels(cfg):
    oa, _ = make_object(cfg, "bottle", base_seed=0)
    p = {"object_ids": [oa], "name": "t", "dataset_id": "r1", "imgsz": 320, "seed": 4, "augmentation": {"copy_paste_per_image": 1, "bg_only_fraction": 0}}
    dsbuild.run_build(cfg, p, lambda *a: None)
    dsbuild.run_build(cfg, {**p, "dataset_id": "r0", "augmentation": {**p["augmentation"], "realistic_paste": False}}, lambda *a: None)
    lab = lambda d: {q.name: q.read_text() for q in sorted((cfg.datasets / d / "labels/train").glob("a*.txt"))}
    img = lambda d: {q.name: q.read_bytes() for q in sorted((cfg.datasets / d / "images/train").glob("a*.jpg"))}
    assert lab("r1") and lab("r1") == lab("r0")
    assert img("r1") != img("r0")
    assert read_json(cfg.datasets / "r1" / "build.json")["settings"]["augmentation"]["realistic_paste"] is True
