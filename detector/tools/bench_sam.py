"""SAM2 / fallback latency + propagation benchmark (measurement helper)."""
import json, resource, sys, time
import cv2, numpy as np, torch
torch.set_num_threads(6)
from ultralytics import SAM
from ultralytics.models.sam import SAM2VideoPredictor

video = sys.argv[1]; cls_id = int(sys.argv[2])   # COCO class used only to auto-pick a seed point on frame 0
cap = cv2.VideoCapture(video); frames = []
while len(frames) < 60:
    ok, f = cap.read()
    if not ok: break
    frames.append(f)
H, W = frames[0].shape[:2]
res = {"video_size": [W, H], "frames": len(frames)}
def rss(): return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
from ultralytics import YOLO
_r = YOLO("/weights/yolo26s-seg.pt").predict(frames[0], classes=[cls_id], conf=0.3, verbose=False, device="cpu")[0]
_b = _r.boxes.xyxy[0].tolist(); px, py_ = (_b[0] + _b[2]) / 2, (_b[1] + _b[3]) / 2; res["seed_px"] = [round(px), round(py_)]
m = SAM("/weights/sam2.1_t.pt")
for (w, h) in ((640, 360), (640, 480)):
    img = cv2.resize(frames[0], (w, h)); ts = []
    for i in range(4):
        t = time.perf_counter()
        r = m.predict(img, points=[[px * w / W, py_ * h / H]], labels=[1], device="cpu", verbose=False)
        ts.append(time.perf_counter() - t)
    res[f"sam2_single_{w}x{h}_ms"] = {"first": round(ts[0] * 1000), "warm_median": round(float(np.median(ts[1:])) * 1000)}
res["peak_rss_mb_after_single"] = rss()
cv2.VideoWriter  # write 60-frame clip
out = "/tmp/clip.mp4"; vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 15, (W, H))
for f in frames: vw.write(f)
vw.release()
for imgsz in (1024, 512):
    try:
        ov = dict(conf=0.25, task="segment", mode="predict", imgsz=imgsz, model="/weights/sam2.1_t.pt", device="cpu", verbose=False, save=False)
        pr = SAM2VideoPredictor(overrides=ov)
        t0 = time.perf_counter(); stamps = []; n = 0; areas = []
        for r in pr(source=out, points=[px, py_], labels=[1], stream=True):
            stamps.append(time.perf_counter()); n += 1
            areas.append(int(r.masks.data.sum()) if r.masks is not None and len(r.masks) else 0)
        per = np.diff(stamps)
        res[f"sam2_video_imgsz{imgsz}"] = {"frames": n, "first_frame_s": round(stamps[0] - t0, 2), "per_frame_ms_median": round(float(np.median(per)) * 1000),
            "per_frame_ms_mean": round(float(per.mean()) * 1000), "total_s": round(stamps[-1] - t0, 1), "nonempty_masks": int(sum(a > 0 for a in areas)), "peak_rss_mb": rss()}
    except Exception as e:
        res[f"sam2_video_imgsz{imgsz}"] = {"error": repr(e)[:300]}
    print(json.dumps(res), flush=True)
# fallback: MobileSAM with box prompt re-seeded from previous mask bbox
try:
    mm = SAM("/weights/mobile_sam.pt"); box = None; ts = []; ok_n = 0
    for i, f in enumerate(frames[:30]):
        t = time.perf_counter()
        if box is None:
            r = mm.predict(f, points=[[px, py_]], labels=[1], device="cpu", verbose=False)
        else:
            r = mm.predict(f, bboxes=[box], device="cpu", verbose=False)
        ts.append(time.perf_counter() - t)
        if r[0].masks is not None and len(r[0].masks):
            mk = r[0].masks.data[0].cpu().numpy() > 0
            ys, xs = np.where(mk)
            if len(xs):
                ok_n += 1; sx = W / mk.shape[1]; sy = H / mk.shape[0]
                bx = [xs.min() * sx, ys.min() * sy, xs.max() * sx, ys.max() * sy]
                pad = 0.1 * max(bx[2] - bx[0], bx[3] - bx[1])
                box = [max(0, bx[0] - pad), max(0, bx[1] - pad), min(W, bx[2] + pad), min(H, bx[3] + pad)]
    res["mobilesam_box_reseed"] = {"frames": len(ts), "per_frame_ms_median": round(float(np.median(ts[1:])) * 1000), "masks_found": ok_n, "peak_rss_mb": rss()}
except Exception as e:
    res["mobilesam_box_reseed"] = {"error": repr(e)[:300]}
print("FINAL " + json.dumps(res), flush=True)
