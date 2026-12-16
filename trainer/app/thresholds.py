"""Per-object confidence thresholds, computed after training on the dataset's VALIDATION images.

The pure part (matching + threshold sweep) needs only numpy and is unit-tested without torch:
  compute_thresholds(images, names, basis) -> (thresholds {name: float}, info {...})
  images: [{"gt": [(cls, box)], "pred": [(cls, score, box)]}, ...]   boxes xyxy, any consistent unit (IoU is invariant
          to per-axis scaling, so normalised 0..1 coordinates work as well as pixels)
Per class: predictions of that class (all images) are matched greedily by score to unmatched ground-truth boxes of the
same class with IoU >= 0.5 (a prediction of another class never matches -> counts as a false positive for its own class).
For every threshold 0.05..0.95 (step 0.01): precision, recall, F1. Selection (V6): the "near-best plateau" is the
contiguous run of grid thresholds with F1 >= max F1 - 0.01 that contains a best point (several such runs: the widest,
then the lower one); the class gets the MIDPOINT of that plateau (lower grid point on a half step), capped at 0.60 and
floored at 0.15. Before V6 the top of the plateau won, which gave 0.78-0.90 on clean validation sets - too strict for a new
camera. Classes with < 8 validation instances get the default 0.35 ("not_enough_data"); classes the model never finds on
validation (best F1 = 0) also get 0.35 ("no_detections").

Held-out test (V6): evaluate_test() runs the final model ONCE on the dataset's test images (images/test, see
app.dsbuild) at each class's own threshold and counts found / missed / false per class (held_out_metrics(), same matching).

predict_files() is the only function that touches ultralytics (lazy import); the worker isolates both evaluations in
try/except.
"""
import math
from pathlib import Path

DEFAULT = 0.35
LO = 0.15                       # floor
THRESH_MAX = 0.60               # cap (V6; was 0.90): a threshold that high misses the object on a new camera
PLATEAU_TOL = 0.01              # thresholds whose F1 is within this of the best F1 form the near-best plateau
MIN_INSTANCES = 8
IOU = 0.5
PRED_CONF = 0.05
GRID = [round(0.05 + 0.01 * i, 2) for i in range(91)]          # 0.05 .. 0.95
BASIS_VAL, BASIS_HELD_OUT = "validation_session", "held_out_frames"


def box_iou(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def match_class(images, cls, iou=IOU):
    """-> (scores sorted descending, true-positive flag per score, number of ground-truth instances) for one class."""
    preds, n_gt = [], 0
    for k, im in enumerate(images):
        n_gt += sum(1 for c, _ in im.get("gt", ()) if c == cls)
        preds += [(float(s), k, b) for c, s, b in im.get("pred", ()) if c == cls]
    preds.sort(key=lambda p: -p[0])
    used, scores, tp = set(), [], []
    for s, k, b in preds:
        best, bi = 0.0, None
        for gi, (c, g) in enumerate(images[k].get("gt", ())):
            if c != cls or (k, gi) in used:
                continue
            v = box_iou(b, g)
            if v > best:
                best, bi = v, gi
        hit = bi is not None and best >= iou
        if hit:
            used.add((k, bi))
        scores.append(s)
        tp.append(hit)
    return scores, tp, n_gt


def prf_at(scores, tp, n_gt, t):
    """Precision / recall / F1 when only predictions with score >= t are kept."""
    n_tp = sum(1 for s, h in zip(scores, tp) if s >= t and h)
    n_pred = sum(1 for s in scores if s >= t)
    p = n_tp / n_pred if n_pred else 0.0
    r = n_tp / n_gt if n_gt else 0.0
    f = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return p, r, f


def sweep(scores, tp, n_gt, grid=GRID):
    return [(t, *prf_at(scores, tp, n_gt, t)) for t in grid]


def plateau(sw, tol=PLATEAU_TOL):
    """sw = sweep() rows (t, p, r, f) on the ascending grid -> (lo index, hi index, best F1) of the near-best plateau:
    the contiguous run of rows with F1 >= best - tol that contains a best-F1 row. Several such runs (disjoint near-best
    regions): the widest, ties -> the lower one. A contiguous run (not "every near-best threshold") so the midpoint can
    never land in a dip between two separate good regions."""
    best = max(f for _t, _p, _r, f in sw)
    runs, start = [], None
    for i, (_t, _p, _r, f) in enumerate(sw + [(None, 0, 0, -1.0)]):
        near = f >= best - tol - 1e-12
        if near and start is None:
            start = i
        elif not near and start is not None:
            runs.append((start, i - 1))
            start = None
    runs = [(a, b) for a, b in runs if any(sw[k][3] >= best - 1e-12 for k in range(a, b + 1))]
    a, b = max(runs, key=lambda r: (r[1] - r[0], -r[0]))
    return a, b, best


def class_threshold(scores, tp, n_gt, basis=None) -> dict:
    """Threshold record for one class (see module doc)."""
    def rec(t, status, span=None, capped=False):
        p, r, f = prf_at(scores, tp, n_gt, t)
        out = {"threshold": round(t, 2), "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
               "val_instances": n_gt, "status": status, "plateau": span, "capped": capped}
        if basis:
            out["basis"] = basis
        return out
    if n_gt < MIN_INSTANCES:
        return rec(DEFAULT, "not_enough_data")
    sw = sweep(scores, tp, n_gt)
    a, b, best_f = plateau(sw)
    if best_f <= 0:
        return rec(DEFAULT, "no_detections")
    mid = GRID[(a + b) // 2]
    return rec(min(max(mid, LO), THRESH_MAX), "ok", [GRID[a], GRID[b]], mid > THRESH_MAX)


def compute_thresholds(images, names, basis=BASIS_VAL, class_basis=None, iou=IOU):
    """-> (thresholds {name: float} for every class, info dict). class_basis: optional {name: basis} per class."""
    images = list(images)
    classes, thr = {}, {}
    for ci, n in enumerate(names):
        scores, tp, n_gt = match_class(images, ci, iou)
        r = class_threshold(scores, tp, n_gt, (class_basis or {}).get(n))
        classes[n] = r
        thr[n] = r["threshold"]
    info = {"basis": basis, "method": f"midpoint of the near-best F1 plateau (F1 >= max - {PLATEAU_TOL}) on validation images "
                                        f"(IoU >= {iou} on boxes), capped at {THRESH_MAX}, floor {LO}",
            "default": DEFAULT, "min_instances": MIN_INSTANCES, "pred_conf": PRED_CONF, "val_images": len(images),
            "classes": classes}
    return thr, info


# ---------------- dataset side (no torch) ----------------
def label_boxes(txt: str):
    """YOLO label text (segment polygons 'c x y x y ...' or boxes 'c cx cy w h', normalised) -> [(cls, xyxy)]."""
    out = []
    for line in txt.splitlines():
        v = line.split()
        if len(v) < 5:
            continue
        try:
            c, nums = int(float(v[0])), [float(x) for x in v[1:]]
        except ValueError:
            continue
        if not all(math.isfinite(x) for x in nums):
            continue
        if len(nums) == 4:
            cx, cy, w, h = nums
            out.append((c, [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
        else:
            xs, ys = nums[0::2], nums[1::2]
            out.append((c, [min(xs), min(ys), max(xs), max(ys)]))
    return out


def split_ground_truth(ds: Path, split: str) -> dict:
    """{image stem: [(cls, xyxy normalised)]} for every image of one split (val / test) of a built dataset."""
    ds = Path(ds)
    gt = {}
    for img in sorted((ds / "images" / split).glob("*")):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png", ".bmp"):
            continue
        lab = ds / "labels" / split / (img.stem + ".txt")
        gt[img.stem] = label_boxes(lab.read_text(encoding="utf-8")) if lab.exists() else []
    return gt


def val_ground_truth(ds: Path) -> dict:
    return split_ground_truth(ds, "val")


def _build_json(ds: Path) -> dict:
    import json
    try:
        b = json.loads((Path(ds) / "build.json").read_text(encoding="utf-8"))
        return b if isinstance(b, dict) else {}
    except (OSError, ValueError):
        return {}


def basis_of(build: dict, names) -> tuple[str, dict]:
    """Validation basis from the dataset's build.json: overall + per class. 'held_out_frames' when validation came from
    time blocks of the training recording (no separate validation session). Older builds (no 'val_basis') are inferred from
    their val_policy / warnings."""
    build = build or {}
    per = build.get("val_basis")
    if not isinstance(per, dict):
        pol = (build.get("settings") or {}).get("val_policy", "val_sessions")
        fallback = pol != "val_sessions" or any("time blocks" in str(w) or "time-block" in str(w) for w in build.get("warnings") or [])
        per = {n: BASIS_HELD_OUT if fallback else BASIS_VAL for n in names}
    per = {n: per.get(n, BASIS_HELD_OUT) for n in names}
    overall = BASIS_HELD_OUT if any(v == BASIS_HELD_OUT for v in per.values()) else BASIS_VAL
    return overall, per


def predict_files(weights, ds, split, gt, imgsz, conf=PRED_CONF, batch=16):
    """Run the model (ultralytics) on the images of `split` that have ground truth -> [{"gt", "pred"}] in file order."""
    from ultralytics import YOLO
    model = YOLO(str(weights))
    files = [p for p in sorted((Path(ds) / "images" / split).glob("*")) if p.stem in gt]
    images = []
    for i in range(0, len(files), batch):
        chunk = files[i:i + batch]
        res = model.predict([str(p) for p in chunk], conf=conf, imgsz=int(imgsz), device="cpu", verbose=False, max_det=100)
        for p, r in zip(chunk, res):
            b = r.boxes
            xy = b.xyxyn.cpu().numpy().tolist() if b is not None and len(b) else []
            sc = b.conf.cpu().numpy().tolist() if xy else []
            cl = b.cls.cpu().numpy().astype(int).tolist() if xy else []
            images.append({"gt": gt[p.stem], "pred": list(zip(cl, sc, xy))})
    return images


def evaluate_model(weights, ds, imgsz, names, conf=PRED_CONF, batch=16):
    """Run the trained model (ultralytics) on the validation images and compute thresholds. Raises on any failure."""
    ds = Path(ds)
    gt = val_ground_truth(ds)
    if not gt:
        raise ValueError("dataset has no validation images")
    basis, per = basis_of(_build_json(ds), names)
    return compute_thresholds(predict_files(weights, ds, "val", gt, imgsz, conf, batch), names, basis, per)


# ---------------- held-out test (V6) ----------------
TEST_BASES = ("separate_session", "time_block")


def held_out_metrics(images, names, thresholds=None, class_basis=None, iou=IOU) -> dict:
    """Per class on the test images, keeping predictions with score >= the class's threshold (DEFAULT if it has none):
    found (TP), missed (FN), false (FP; a prediction of this class matching none of its objects, on any test image),
    precision, recall. Classes without a test set (class_basis not separate_session/time_block) -> status only."""
    images, thresholds, class_basis = list(images), thresholds or {}, class_basis or {}
    out = {}
    for ci, n in enumerate(names):
        b = class_basis.get(n)
        if b not in TEST_BASES:
            out[n] = {"basis": b or "off", "status": b if b in ("too_few", "off") else "off"}
            continue
        t = float(thresholds.get(n, DEFAULT))
        scores, tp, n_gt = match_class(images, ci, iou)
        found = sum(1 for sc, h in zip(scores, tp) if sc >= t and h)
        n_pred = sum(1 for sc in scores if sc >= t)
        out[n] = {"basis": b, "status": "ok", "threshold": round(t, 2), "instances": n_gt, "found": found,
                  "missed": n_gt - found, "false": n_pred - found,
                  "precision": round(found / n_pred, 4) if n_pred else None,
                  "recall": round(found / n_gt, 4) if n_gt else None}
    return out


def evaluate_test(weights, ds, imgsz, names, thresholds=None, conf=PRED_CONF, batch=16) -> dict:
    """test_info for the model json: the final model run once on the held-out test images. Raises on any failure.
    A dataset without test images (built before V6, test_split off, or every class too_few) -> images 0, no prediction."""
    import time
    t0 = time.time()
    ds = Path(ds)
    per = _build_json(ds).get("test_basis")
    per = {n: (per or {}).get(n) or "off" for n in names} if isinstance(per, dict) else {n: "off" for n in names}
    gt = split_ground_truth(ds, "test")
    images = predict_files(weights, ds, "test", gt, imgsz, conf, batch) if gt else []
    if not images:
        per = {n: (b if b not in TEST_BASES else "too_few") for n, b in per.items()}
    return {"images": len(images), "iou": IOU, "default_threshold": DEFAULT,
            "classes": held_out_metrics(images, names, thresholds, per), "seconds": round(time.time() - t0, 1)}
