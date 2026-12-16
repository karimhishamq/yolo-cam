"""Dataset build job body: labels -> YOLO-seg dataset with offline copy-paste augmentation (cv2 + numpy only).
Validation = original frames of role=val sessions (fallback: time blocks of the train session, with a warning).
Augmentation applies to TRAIN only; backgrounds / cutouts come only from train-partition frames, never from val.
Approved photos of the background library (app.library, V6) are used for TRAIN images only (paste backgrounds and
background-only images); validation stays the customers' own validation frames.
Held-out TEST split (V6, build option test_split, default on): per class real frames that are never used for training,
epoch selection or thresholds - a whole extra recording session (`separate_session`, objects with >= 3 sessions) or a
contiguous time block of the training session with GAP frames dropped on both sides (`time_block`); `too_few` when that
would not give MIN_TEST instances. Written to images/test + labels/test, deliberately NOT referenced from data.yaml
(Ultralytics never sees it); build.json lists test_images + test_basis per class. test_split=False builds exactly the
pre-test-split dataset."""
import hashlib
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from . import augment, dataset, geom, library
from .util import now_iso, read_json, write_json_atomic

DEFAULT_AUG = {"copy_paste_per_image": 3, "bg_only_fraction": 0.1, "flip": True, "hsv": True, "scale_range": [0.6, 1.4],
               "rotate_deg": 15.0, "blur_max": 1.2, "noise_max": 5.0, "jpeg_quality": [55, 95], "distractor_prob": 0.25,
               "extra_object_prob": 0.3, "background_sources": ["frames", "generated"], "min_visible": 0.55,
               # realistic pasting (V5): soft feathered edges, partial colour/lighting match to the local background,
               # soft contact shadow. realistic_paste=False reproduces the pre-V5 composites exactly.
               "realistic_paste": True, "shadow_prob": 0.35, "color_match": 0.6, "feather_px": 4.0,
               # background photo library (V6): approved photos (Backgrounds tab) replace this share of the paste
               # backgrounds and of the background-only images. No approved photo (or library_bg=False) = the V5 dataset.
               "library_bg": True, "library_bg_share": 0.5}
GAP = 3
TEST_FRAC = 0.12        # time-block test: share of the training-session frames held out
TEST_POS = 0.15         # ... starting at this position of the clip (val time blocks sit at 40 % and at the end)
TEST_MAX_FRAC = 0.2     # never hold out more than this share (else: too_few)
MIN_TEST = 5            # instances needed for a class's test set
TEST_SEPARATE, TEST_BLOCK, TEST_TOO_FEW, TEST_OFF = "separate_session", "time_block", "too_few", "off"


def norm_aug(a):
    a = dict(a or {})
    if "copy_paste_multiplier" in a and "copy_paste_per_image" not in a:
        a["copy_paste_per_image"] = a.pop("copy_paste_multiplier")
    if "scale" in a and "scale_range" not in a:
        a["scale_range"] = a.pop("scale")
    if "rotate" in a and "rotate_deg" not in a:
        a["rotate_deg"] = a.pop("rotate")
    out = dict(DEFAULT_AUG)
    out.update({k: v for k, v in a.items() if k in DEFAULT_AUG and v is not None})
    out["copy_paste_per_image"] = int(min(max(out["copy_paste_per_image"], 0), 10))
    out["bg_only_fraction"] = float(min(max(out["bg_only_fraction"], 0.0), 0.5))
    out["scale_range"] = [float(min(out["scale_range"])), float(max(out["scale_range"]))]
    out["jpeg_quality"] = [int(min(out["jpeg_quality"])), int(max(out["jpeg_quality"]))]
    out["rotate_deg"] = float(min(max(out["rotate_deg"], 0), 60))
    out["flip"], out["hsv"] = bool(out["flip"]), bool(out["hsv"])
    out["realistic_paste"] = bool(out["realistic_paste"])
    out["shadow_prob"] = _num(out["shadow_prob"], DEFAULT_AUG["shadow_prob"], 0.0, 1.0)
    out["color_match"] = _num(out["color_match"], DEFAULT_AUG["color_match"], 0.0, 1.0)
    out["feather_px"] = _num(out["feather_px"], DEFAULT_AUG["feather_px"], 0.0, 8.0)
    out["library_bg"] = bool(out["library_bg"])
    out["library_bg_share"] = _num(out["library_bg_share"], DEFAULT_AUG["library_bg_share"], 0.0, 1.0)
    return out


def library_pool(cfg, aug, names):
    """Approved library photos usable for this build (app.library): none when library_bg is off or the share is 0.
    Photos whose COCO labels are similar to a class being trained are skipped (they may show the object, unlabelled)."""
    lib = library.Library(cfg.data)
    if not aug["library_bg"] or aug["library_bg_share"] <= 0:
        return lib, {"ids": [], "skipped_similar": 0, "approved": 0}
    return lib, lib.approved(names)


def _lib_bg(lib, ids, rl, W, H, used):
    """One library photo as a W x H background (random crop to the frame aspect + mirror, drawn from `rl`), or None if
    the file vanished (rejected during the build)."""
    pid = ids[int(rl.integers(0, len(ids)))]
    img = lib.load(pid)
    if img is None:
        return None
    used.add(pid)
    return library.cover(img, W, H, rl)


def _num(v, default, lo, hi):
    """Clamp a numeric setting; junk (strings, NaN, booleans) -> default."""
    try:
        if isinstance(v, bool):
            raise TypeError
        v = float(v)
    except (TypeError, ValueError):
        return float(default)
    return float(min(max(v, lo), hi)) if v == v else float(default)


def split_time_blocks(fids, gap=GAP, frac=0.2):
    """Contiguous hold-out blocks (middle + end) with a gap of dropped frames around them. Returns (train, val)."""
    n = len(fids)
    hold = max(3, round(frac * n))
    b_end = hold - hold // 2
    b_mid = hold // 2
    mid0 = int(n * 0.4)
    blocks = [(n - b_end, n), (mid0, mid0 + b_mid)] if b_mid else [(n - b_end, n)]
    val, drop = set(), set()
    for a, b in blocks:
        val.update(range(a, b))
        drop.update(range(max(0, a - gap), a))
        drop.update(range(b, min(n, b + gap)))
    train = [f for i, f in enumerate(fids) if i not in val and i not in drop]
    return train, [f for i, f in enumerate(fids) if i in val]


def norm_test_split(v) -> bool:
    """Build option test_split: missing / junk -> True (the default); booleans and 0/1, "true"/"false" as given."""
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    if isinstance(v, str) and v.strip().lower() in ("false", "0", "no", "off"):
        return False
    return True


def split_test_block(items, gap=GAP, frac=TEST_FRAC, pos=TEST_POS, min_n=MIN_TEST, max_frac=TEST_MAX_FRAC):
    """Contiguous test block from the (time-ordered) training frames, `gap` neighbours dropped on both sides so
    near-duplicate frames never end up in train. Returns (train, test); test == [] when the clip is too short."""
    m = len(items)
    hold = max(min_n, round(frac * m))
    if m == 0 or hold > max_frac * m:
        return list(items), []
    a = min(int(m * pos), m - hold)
    b = a + hold
    return list(items[:max(0, a - gap)]) + list(items[b + gap:]), list(items[a:b])


def pick_test_session(cands, seed, oid):
    """Deterministic choice among candidate sessions [(sdir, role, frames)]: validation-role recordings first (recorded
    elsewhere, like validation), then by a seed + id hash."""
    def key(c):
        return (c[1] != "val", hashlib.sha256(f"{seed}:{oid}:{c[0].name}".encode()).hexdigest())
    return min(cands, key=key) if cands else None


def _poly_norm(poly, W, H):
    return [(min(max(x / W, 0), 1), min(max(y / H, 0), 1)) for x, y in poly]


def _line(cls, poly, W, H):
    return f"{cls} " + " ".join(f"{x:.5f} {y:.5f}" for x, y in _poly_norm(poly, W, H))


def class_names(objs):
    """Class name per object: its class_name, else its name. Imports already give every object a unique name (pen, pen2,
    pen3... see submissions.unique_name); as a safety net, a name repeated within one build is numbered the same way.
    Comparison is case-insensitive (class names must be unique in the model package)."""
    from .submissions import unique_name
    out, seen = [], set()
    for o in objs:
        n = unique_name(str(o.get("class_name") or o["name"]), seen)
        out.append(n)
        seen.add(n.lower())
    return out


def load_scaled(path, work):
    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    s = min(1.0, work / max(h, w))
    if s < 1:
        img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return img, s


def run_build(cfg, params, progress=lambda done, total, phase=None: None):
    t0 = time.time()
    aug = norm_aug(params.get("augmentation"))
    seed = int(params.get("seed") if params.get("seed") is not None else 1234)
    imgsz = int(params.get("imgsz") or 480)
    work = max(640, imgsz)
    policy = params.get("val_policy", "val_sessions")
    test_split = norm_test_split(params.get("test_split"))
    warnings = []
    objs = []
    for oid in dict.fromkeys(params["object_ids"]):
        o = read_json(cfg.objects / oid / "object.json")
        if not o:
            raise ValueError(f"object {oid} not found")
        objs.append(o)
    if not objs:
        raise ValueError("no objects")
    names = class_names(objs)
    # ---- 1) collect eligible labels and the train/val partition per object ----
    parts = []      # per class: {"train":[(sdir,fid,poly)], "val":[...], "train_session":..}
    for ci, o in enumerate(objs):
        sess, roles = {}, []
        sd = cfg.objects / o["id"] / "sessions"
        for s in sorted(sd.iterdir()) if sd.exists() else []:
            j = read_json(s / "session.json")
            if j:
                sess[j["role"]] = s
                roles.append((s, j["role"]))
        def eligible(s):
            out = []
            for l in sorted((s / "labels").glob("*.json")) if (s / "labels").is_dir() else []:
                lab = read_json(l)
                if lab and len(lab.get("polygon") or []) >= 3 and (lab["status"] == "accepted" or (lab["status"] == "auto" and "too_large" not in lab.get("flags", []))):
                    out.append((s, lab["fid"], lab["polygon"], lab))
            return out
        tr = eligible(sess["train"]) if "train" in sess else []
        va = eligible(sess["val"]) if "val" in sess else []
        if not tr:
            raise ValueError(f"object '{o['name']}' has no accepted/auto labels in its train session")
        if policy == "val_sessions" and va:
            train, val = tr, va
            basis = "validation_session"
        else:
            basis = "held_out_frames"
            if policy == "val_sessions":
                warnings.append(f"WARNING: object '{o['name']}' has no usable val session; validation uses time blocks of the train session "
                                f"(same background as training - metrics will look optimistic)")
            else:
                warnings.append(f"object '{o['name']}': time-block validation requested (same background as training; optimistic metrics)")
            ids = [x[1] for x in tr]
            ttrain, tval = split_time_blocks(ids)
            tset, vset = set(ttrain), set(tval)
            train = [x for x in tr if x[1] in tset]
            val = [x for x in tr if x[1] in vset]
        test, tbasis = [], TEST_OFF
        if test_split:
            # a whole recording that is neither the training session nor the validation session in use
            used = {sess["train"], sess["val"] if basis == "validation_session" else None}
            cands = [(s, r, eligible(s)) for s, r in roles if s not in used] if len(roles) >= 3 else []
            pick = pick_test_session([c for c in cands if len(c[2]) >= MIN_TEST], seed, o["id"])
            if pick:
                test, tbasis = pick[2], TEST_SEPARATE
            else:
                train, test = split_test_block(train)
                tbasis = TEST_BLOCK if test else TEST_TOO_FEW
        if len(train) < 1 or len(val) < 1:
            raise ValueError(f"object '{o['name']}': not enough labelled frames for a train/val split")
        parts.append({"train": train, "val": val, "test": test, "cls": ci, "basis": basis, "test_basis": tbasis})
    n_orig = sum(len(p["train"]) for p in parts)
    n_val = sum(len(p["val"]) for p in parts)
    n_test = sum(len(p["test"]) for p in parts)
    n_aug_target = n_orig * aug["copy_paste_per_image"]
    n_bg = round(aug["bg_only_fraction"] * (n_orig + n_aug_target))
    total = n_val + n_test + n_orig + n_aug_target + n_bg + 1
    did = params["dataset_id"]
    tmp = cfg.datasets / f".tmp-{did}"
    shutil.rmtree(tmp, ignore_errors=True)
    for sp in ("train", "val") + (("test",) if n_test else ()):
        (tmp / "images" / sp).mkdir(parents=True)
        (tmp / "labels" / sp).mkdir(parents=True)
    done = 0
    per_class = {n: {"train_original": 0, "train_augmented": 0, "val": 0, **({"test": 0} if test_split else {})} for n in names}

    def save(split, name, img, labels, W, H, q=92):
        cv2.imwrite(str(tmp / "images" / split / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, q])
        (tmp / "labels" / split / f"{name}.txt").write_text("\n".join(_line(c, p, W, H) for c, p in labels))

    # ---- 2) validation + original train frames ----
    for p in parts:
        ci = p["cls"]
        for split, key in (("val", "val"), ("train", "train")):
            for s, fid, poly, lab in p[key]:
                img, sc = load_scaled(s / "selected" / f"{fid}.jpg", work)
                H, W = img.shape[:2]
                poly = [[x * sc, y * sc] for x, y in poly]
                save(split, f"c{ci}_{'v' if split == 'val' else 't'}_{fid}", img, [(ci, poly)], W, H)
                per_class[names[ci]]["val" if split == "val" else "train_original"] += 1
                done += 1
                progress(done, total, "writing original frames")
        # held-out test frames: real frames only, written as they are (no copy-paste, augmentation or library photo)
        for s, fid, poly, lab in p["test"]:
            img, sc = load_scaled(s / "selected" / f"{fid}.jpg", work)
            H, W = img.shape[:2]
            save("test", f"c{ci}_x_{fid}", img, [(ci, [[x * sc, y * sc] for x, y in poly])], W, H)
            per_class[names[ci]]["test"] += 1
            done += 1
            progress(done, total, "writing test frames")
    # ---- 3) background pool + cutout list (train partition only) ----
    rngp = np.random.default_rng([seed, 1])
    cut_src = []     # (class, sdir, fid, poly_scaled, scale) - small structure; images loaded on demand
    bgs = []
    for p in parts:
        for s, fid, poly, lab in p["train"]:
            cut_src.append((p["cls"], s, fid, poly))
    order = list(rngp.permutation(len(cut_src)))[:90]
    want_frames = "frames" in aug["background_sources"]
    if want_frames:
        for k, i in enumerate(order):
            ci, s, fid, poly = cut_src[i]
            img, sc = load_scaled(s / "selected" / f"{fid}.jpg", work)
            b = augment.clean_background(img, [[x * sc, y * sc] for x, y in poly], np.random.default_rng([seed, 2, k]))
            if b is not None:
                bgs.append(b)
    n_frame_bgs = len(bgs)
    if not bgs and want_frames:
        warnings.append("no usable frame backgrounds (objects fill the frame); using generated backgrounds only")
    ref_img, _ = load_scaled(cut_src[0][1] / "selected" / f"{cut_src[0][2]}.jpg", work)
    CH, CW = ref_img.shape[:2]
    synth = [augment.synthetic_bg(np.random.default_rng([seed, 3, k]), CW, CH) for k in range(8)]
    if "generated" in aug["background_sources"] or not bgs:
        bgs_all = bgs + synth
    else:
        bgs_all = bgs
    # library photos: drawn from their own streams ([seed, 7, i] composites, [seed, 8, k] background-only), so every
    # other draw - and with no usable photo the whole dataset - is the same as without the library (V5)
    lib, pool = library_pool(cfg, aug, names)
    lib_ids, lib_share, lib_used = pool["ids"], aug["library_bg_share"], set()
    n_lib_comp = n_lib_bg = 0
    # ---- 4) augmented composites ----
    sample_every = max(1, n_aug_target // 12)
    samples = []
    made = 0
    gi = 0
    skipped = 0
    for ci, s, fid, poly in cut_src:
        for k in range(aug["copy_paste_per_image"]):
            rng = np.random.default_rng([seed, 4, gi])
            gi += 1
            img, sc = load_scaled(s / "selected" / f"{fid}.jpg", work)
            cuts = [{"cls": ci, "cut": augment.make_cutout(img, [[x * sc, y * sc] for x, y in poly])}]
            if len(cut_src) > 1 and rng.random() < aug["extra_object_prob"]:
                c2 = cut_src[int(rng.integers(0, len(cut_src)))]
                im2, sc2 = load_scaled(c2[1] / "selected" / f"{c2[2]}.jpg", work)
                cuts.append({"cls": c2[0], "cut": augment.make_cutout(im2, [[x * sc2, y * sc2] for x, y in c2[3]])})
                if rng.random() < 0.5:
                    cuts.reverse()
            bg = bgs_all[int(rng.integers(0, len(bgs_all)))]
            from_lib = False
            if lib_ids:
                rl = np.random.default_rng([seed, 7, gi - 1])
                if rl.random() < lib_share:
                    lb = _lib_bg(lib, lib_ids, rl, CW, CH, lib_used)
                    if lb is not None:
                        bg, from_lib = lb, True
            if rng.random() < 0.3:        # random zoom/crop of the background for variety
                z = rng.uniform(1.0, 1.4)
                cw_, ch_ = int(CW / z), int(CH / z)
                x_, y_ = int(rng.integers(0, CW - cw_ + 1)), int(rng.integers(0, CH - ch_ + 1))
                bg = cv2.resize(bg[y_:y_ + ch_, x_:x_ + cw_], (CW, CH))
            res = augment.compose(bg, cuts, rng, aug, bg_pool=bgs_all, min_vis=aug["min_visible"],
                                  rng_fx=np.random.default_rng([seed, 6, gi - 1]))   # realism draws: own stream, same placements
            done += 1
            progress(done, total, "generating copy-paste images")
            if res is None:
                skipped += 1
                continue
            out, labels, _ = res
            out, q = augment.finish_image(out, rng, aug)
            save("train", f"a{made:05d}", out, labels, CW, CH, q)
            n_lib_comp += from_lib
            for c, _p in labels:
                per_class[names[c]]["train_augmented"] += 1
            if made % sample_every == 0 and len(samples) < 12:
                samples.append(augment.draw_labels(out, labels))
            made += 1
    # ---- 5) background-only images ----
    for k in range(n_bg):
        rng = np.random.default_rng([seed, 5, k])
        bg = bgs_all[int(rng.integers(0, len(bgs_all)))]
        if lib_ids:
            rl = np.random.default_rng([seed, 8, k])
            if rl.random() < lib_share:
                lb = _lib_bg(lib, lib_ids, rl, CW, CH, lib_used)
                if lb is not None:
                    bg, n_lib_bg = lb, n_lib_bg + 1
        out, q = augment.finish_image(bg, rng, aug)
        save("train", f"b{k:05d}", out, [], CW, CH, q)
        done += 1
        progress(done, total, "writing background-only images")
    # ---- 6) contact sheet, yaml, report ----
    if samples:
        th = [cv2.resize(s, (320, round(320 * s.shape[0] / s.shape[1]))) for s in samples]
        h0 = max(t.shape[0] for t in th)
        rows = []
        for r in range(0, len(th), 4):
            row = [np.pad(t, ((0, h0 - t.shape[0]), (0, 0), (0, 0))) for t in th[r:r + 4]]
            while len(row) < 4:
                row.append(np.zeros_like(row[0]))
            rows.append(np.hstack(row))
        cv2.imwrite(str(tmp / "contact.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    (tmp / "data.yaml").write_text(yaml.safe_dump({"path": str(cfg.datasets / did), "train": "images/train", "val": "images/val",
                                                   "names": {i: n for i, n in enumerate(names)}}, allow_unicode=True, sort_keys=False))
    progress(done, total, "validating")
    rep = dataset.validate_dataset(tmp)
    counts = rep["counts"]
    for n, c in per_class.items():
        if c["train_original"] + c["train_augmented"] < 20:
            warnings.append(f"class '{n}' has only {c['train_original'] + c['train_augmented']} training instances")
    build = {"id": did, "name": params.get("name"), "created": now_iso(), "classes": names, "object_ids": [o["id"] for o in objs],
             "customers": sorted({o["customer"] for o in objs if o.get("customer")}),
             "settings": {"augmentation": aug, "val_policy": policy, "test_split": test_split, "seed": seed, "imgsz": imgsz,
                          "work_long_side": work},
             "counts": {**{k: counts[k] for k in ("train_images", "val_images", "train_background", "val_background")},
                        "test_images": counts.get("test_images", 0),
                        "per_class": per_class, "augmented_images": made, "augmented_skipped": skipped,
                        "original_train_images": n_orig, "frame_backgrounds": n_frame_bgs,
                        "library": {"photos_used": len(lib_used), "composites": n_lib_comp, "background_only": n_lib_bg,
                                    "available": len(lib_ids), "approved": pool["approved"],
                                    "skipped_similar": pool["skipped_similar"]}},
             "library_photos_used": len(lib_used),
             "train_images": counts["train_images"], "val_images": counts["val_images"],
             "test_images": counts.get("test_images", 0),
             # per class: separate_session | time_block | too_few | off (never used for training, epochs or thresholds)
             "test_basis": {names[p["cls"]]: p["test_basis"] for p in parts},
             "val_basis": {names[p["cls"]]: p["basis"] for p in parts},     # per class: separate validation session or held-out frames
             "warnings": warnings + rep["warnings"], "validator": {"ok": rep["ok"], "errors": rep["errors"]},
             "seed": seed, "seconds": round(time.time() - t0, 1)}
    write_json_atomic(tmp / "build.json", build)
    write_json_atomic(tmp / "build_report.json", build)
    if not rep["ok"]:
        shutil.rmtree(tmp, ignore_errors=True)
        raise ValueError("built dataset failed validation: " + "; ".join(rep["errors"][:3]))
    shutil.rmtree(cfg.datasets / did, ignore_errors=True)
    tmp.rename(cfg.datasets / did)
    progress(total, total, "done")
    return build


def dataset_digest(root: Path) -> str:
    """Stable hash of all files (names + bytes) - used by the determinism test."""
    h = hashlib.sha256()
    for p in sorted(Path(root).rglob("*")):
        if p.is_file() and p.name not in ("build.json", "build_report.json", "data.yaml"):
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()
