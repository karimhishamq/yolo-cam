"""Mask propagation job body. torch/ultralytics are imported lazily inside run_propagate (worker process only);
the label post-processing (finalize_labels) is pure cv2/numpy and unit-tested.

Ultralytics 8.4.226 API used (verified): SAM2VideoPredictor(overrides=dict(task="segment", mode="predict", imgsz=512,
model=<sam2.1_t.pt>, conf=0.25, device="cpu", verbose=False, save=False)); then
for r in predictor(source="<clip>.mp4", points=[[[x,y],...]], labels=[[1,0,..]], bboxes=[[x1,y1,x2,y2]]?, stream=True)
yields one Results per frame; the prompt is applied to the FIRST frame of the source, so each propagation direction is
written as its own short clip that starts at the seed frame. r.masks.data[0] = bool mask at clip resolution; an empty
mask (object lost) gives r.masks None. Prompts must be in clip pixel coordinates; (1,K,2) points = K prompts for ONE object.
"""
import time
from pathlib import Path

import cv2
import numpy as np

from . import geom
from .util import read_json, write_json_atomic

CLIP_SIDE = 640


def plan_segments(n, seed_idx, direction="both"):
    """seed_idx: sorted frame indexes. Returns [(seed_index, [indexes in propagation order starting at the seed])]
    Each frame is tracked from the nearest seed (midpoint split between seeds)."""
    segs = []
    for k, s in enumerate(seed_idx):
        lo = 0 if k == 0 else (seed_idx[k - 1] + s) // 2 + 1
        hi = n - 1 if k == len(seed_idx) - 1 else (s + seed_idx[k + 1]) // 2
        if direction in ("both", "forward"):
            segs.append((s, list(range(s, hi + 1))))
        if direction in ("both", "backward") and s > lo:
            segs.append((s, list(range(s, lo - 1, -1))))
    return segs


def finalize_labels(sdir: Path, order, results, seed_fids, W, H, seed_area=None):
    """order: temporal fids. results: {fid: {"polygon": [...]|None, "area": f, "bbox": [..]|None, "multi_blob": bool}}.
    Computes flags/status and writes labels/<fid>.json (keeps manual statuses and manually edited polygons)."""
    items = []
    for fid in order:
        r = results.get(fid) or {}
        items.append({"fid": fid, "polygon": r.get("polygon"), "area": r.get("area", 0.0), "bbox": r.get("bbox"),
                      "is_seed": fid in seed_fids, "flags": ["multi_blob"] if r.get("multi_blob") else []})
    geom.compute_flags(items, W, H, seed_area)
    counts = {"auto": 0, "rejected": 0, "kept_manual": 0}
    for it in items:
        old = read_json(sdir / "labels" / f"{it['fid']}.json")
        if old and old.get("edited"):
            counts["kept_manual"] += 1
            continue
        status = geom.default_status(it["flags"])
        manual = False
        if old and old.get("manual") and old.get("status") in ("accepted", "rejected"):
            status, manual = old["status"], True
        lab = {"fid": it["fid"], "polygon": it["polygon"] or [], "bbox": it["bbox"] or [0, 0, 0, 0], "area": it["area"],
               "status": status, "flags": it["flags"], "seed": bool(it["is_seed"]), "score": it.get("iou", 1.0 if it["polygon"] else 0.0),
               "w": W, "h": H}
        if manual:
            lab["manual"] = True
        write_json_atomic(sdir / "labels" / f"{it['fid']}.json", lab)
        counts["kept_manual" if manual else status] += 1
    flag_counts = {}
    for it in items:
        for f in it["flags"]:
            flag_counts[f] = flag_counts.get(f, 0) + 1
    return {"frames": len(items), "flag_counts": flag_counts, **counts}


def write_clip(path, frames_bgr, fps=10):
    h, w = frames_bgr[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames_bgr:
        vw.write(f)
    vw.release()


def run_propagate(jdir: Path, emit):
    from .config import TeachConfig
    cfg = TeachConfig.from_env()
    prm = read_json(jdir / "params.json")
    sdir = cfg.objects / prm["object_id"] / "sessions" / prm["session_id"]
    idx = sorted(read_json(sdir / "selected" / "index.json", []), key=lambda r: r["fid"])
    if not idx:
        emit(ev="error", message="session has no selected frames (run selection first)")
        raise SystemExit(2)
    order = [r["fid"] for r in idx]
    pos = {f: i for i, f in enumerate(order)}
    seeds = [s for s in prm["seeds"] if s["frame_id"] in pos]
    if not seeds:
        emit(ev="error", message="no seed on a selected frame")
        raise SystemExit(2)
    seeds.sort(key=lambda s: pos[s["frame_id"]])
    first = cv2.imread(str(sdir / "selected" / f"{order[0]}.jpg"))
    H, W = first.shape[:2]
    sc = min(1.0, CLIP_SIDE / max(W, H))
    vw_, vh_ = max(2, round(W * sc) // 2 * 2), max(2, round(H * sc) // 2 * 2)
    segs = plan_segments(len(order), [pos[s["frame_id"]] for s in seeds], prm.get("direction", "both"))
    total = sum(len(ix) for _, ix in segs)
    emit(ev="state", state="preparing", phase="loading SAM2")
    import torch
    torch.set_num_threads(cfg.threads)
    from ultralytics.models.sam import SAM2VideoPredictor
    imgsz = int(prm.get("imgsz", 512))
    results, done, t0 = {}, 0, time.time()
    seed_by_idx = {pos[s["frame_id"]]: s for s in seeds}
    for si, (s_idx, ix) in enumerate(segs):
        seed = seed_by_idx[s_idx]
        frames = [cv2.resize(cv2.imread(str(sdir / "selected" / f"{order[i]}.jpg")), (vw_, vh_), interpolation=cv2.INTER_AREA) for i in ix]
        clip = jdir / f"seg{si}.mp4"
        write_clip(clip, frames + ([frames[-1]] if len(frames) < 2 else []))
        kx, ky = vw_ / W, vh_ / H
        pts = [[p["x"] * kx, p["y"] * ky] for p in seed["points"]]
        kw = {}
        if pts:
            kw["points"], kw["labels"] = [pts], [[int(p["label"]) for p in seed["points"]]]
        if seed.get("box"):
            b = seed["box"]
            kw["bboxes"] = [[b[0] * kx, b[1] * ky, b[2] * kx, b[3] * ky]]
        pr = SAM2VideoPredictor(overrides=dict(conf=0.25, task="segment", mode="predict", imgsz=imgsz,
                                               model=str(cfg.weights / "sam2.1_t.pt"), device="cpu", verbose=False, save=False))
        direction = "forward" if len(ix) < 2 or ix[1] > ix[0] else "backward"
        k = 0
        for r in pr(source=str(clip), stream=True, **kw):
            if k >= len(ix):
                break
            fid = order[ix[k]]
            mask = r.masks.data[0].cpu().numpy() if r.masks is not None and len(r.masks) else None
            res = {"polygon": None, "area": 0.0, "bbox": None, "multi_blob": False}
            if mask is not None and mask.any():
                poly, info = geom.mask_to_polygon(mask, W / mask.shape[1], H / mask.shape[0])
                if poly:
                    res = {"polygon": poly, **info}
            results[fid] = res
            k += 1
            done += 1
            emit(ev="progress", done=done, total=total, phase=f"propagating {direction} from frame {seed['frame_id']} ({done}/{total})")
        del pr
    emit(ev="progress", done=total, total=total, phase="computing quality flags")
    sa = results.get(order[pos[seeds[0]["frame_id"]]], {}).get("area") or None
    (sdir / "labels").mkdir(exist_ok=True)
    summary = finalize_labels(sdir, order, results, {s["frame_id"] for s in seeds}, W, H, sa)
    dt = time.time() - t0
    summary.update(seconds=round(dt, 1), sec_per_frame=round(dt / max(total, 1), 2), imgsz=imgsz, segments=len(segs),
                   engine="SAM2VideoPredictor sam2.1_t")
    emit(ev="done", result=summary)
