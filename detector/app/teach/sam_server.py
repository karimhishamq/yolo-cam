"""Persistent interactive SAM2 worker: python -m app.teach.sam_server. One JSON object per line on stdin -> one per line on
stdout. Imports torch/ultralytics (never imported by the detector's API/inference process). Killed by the API when idle /
when a teaching job starts. Weights: WEIGHTS_DIR/sam2.1_t.pt; fallback WEIGHTS_DIR/mobile_sam.pt (MobileSAM) if SAM2
is missing or fails to load."""
import base64
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import geom

MAX_SIDE = 640


def out(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


def overlay(img, mask, pts, lbls):
    ov = img.copy()
    ov[mask > 0] = (0.55 * ov[mask > 0] + 0.45 * np.array([60, 220, 60])).astype(np.uint8)
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ov, cnts, -1, (0, 255, 255), 2)
    for (x, y), l in zip(pts, lbls):
        cv2.circle(ov, (int(x), int(y)), 5, (0, 255, 0) if l else (0, 0, 255), -1)
        cv2.circle(ov, (int(x), int(y)), 6, (255, 255, 255), 1)
    return ov


def main():
    import torch
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    from ultralytics import SAM
    wdir = Path(os.environ.get("WEIGHTS_DIR", "/weights"))
    model = None
    for w in ("sam2.1_t.pt", "mobile_sam.pt"):
        if (wdir / w).is_file():
            try:
                model = SAM(str(wdir / w))
                break
            except Exception as e:  # noqa: BLE001 - try the fallback
                sys.stderr.write(f"could not load {w}: {e}\n")
    if model is None:
        raise SystemExit(f"no SAM weights in {wdir} (sam2.1_t.pt / mobile_sam.pt)")
    # warm-up so the first click is not paying lazy init cost
    model.predict(np.zeros((64, 64, 3), np.uint8), points=[[[32, 32]]], labels=[[1]], device="cpu", verbose=False)
    out({"ready": True, "pid": os.getpid()})
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except ValueError:
            continue
        rid = req.get("id")
        if req.get("op") == "quit":
            return
        if req.get("op") == "ping":
            out({"id": rid, "ok": True})
            continue
        try:
            t0 = time.perf_counter()
            img0 = cv2.imread(req["image"])
            if img0 is None:
                raise ValueError("cannot read image")
            H, W = img0.shape[:2]
            s = min(1.0, MAX_SIDE / max(H, W))
            img = cv2.resize(img0, (round(W * s), round(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else img0
            pts = [[p["x"] * s, p["y"] * s] for p in req["points"]]
            lbls = [int(p["label"]) for p in req["points"]]
            kw = {}
            if req.get("box"):
                kw["bboxes"] = [[v * s for v in req["box"]]]
            if pts:
                kw["points"], kw["labels"] = [pts], [lbls]
            r = model.predict(img, device="cpu", verbose=False, **kw)[0]
            if r.masks is None or len(r.masks) == 0:
                out({"id": rid, "ok": True, "empty": True, "ms": round((time.perf_counter() - t0) * 1000)})
                continue
            mask = r.masks.data[0].cpu().numpy() > 0
            if mask.shape != img.shape[:2]:
                mask = cv2.resize(mask.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            poly, info = geom.mask_to_polygon(mask, W / img.shape[1], H / img.shape[0])
            if poly is None:
                out({"id": rid, "ok": True, "empty": True, "ms": round((time.perf_counter() - t0) * 1000)})
                continue
            prev = overlay(img, mask, pts, lbls)
            ok, buf = cv2.imencode(".jpg", prev, [cv2.IMWRITE_JPEG_QUALITY, 80])
            out({"id": rid, "ok": True, "polygon": poly, **info, "w": W, "h": H,
                 "preview": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode(),
                 "ms": round((time.perf_counter() - t0) * 1000)})
        except Exception as e:                     # keep the worker alive on bad requests
            out({"id": rid, "ok": False, "error": repr(e)[:300]})


if __name__ == "__main__":
    main()
