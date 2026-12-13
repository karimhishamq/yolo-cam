"""Polygon / mask utilities and label-quality flags (numpy + cv2 only, no torch)."""
import cv2
import numpy as np

HARD_FLAGS = ("lost", "tiny")                  # default status = rejected (too_large stays auto but is skipped by the build unless accepted)
MAX_PTS = 120


def poly_area(pts) -> float:
    a = np.asarray(pts, dtype=np.float64)
    if len(a) < 3:
        return 0.0
    x, y = a[:, 0], a[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def poly_bbox(pts):
    a = np.asarray(pts, dtype=np.float64)
    return [round(float(a[:, 0].min()), 1), round(float(a[:, 1].min()), 1), round(float(a[:, 0].max()), 1), round(float(a[:, 1].max()), 1)]


def simplify(cnt, max_pts=MAX_PTS, eps_frac=0.004):
    """approxPolyDP with growing epsilon until <= max_pts points."""
    per = cv2.arcLength(cnt, True)
    eps = max(eps_frac * per, 0.5)
    for _ in range(12):
        ap = cv2.approxPolyDP(cnt, eps, True)
        if len(ap) <= max_pts:
            break
        eps *= 1.4
    return ap.reshape(-1, 2)


def mask_to_polygon(mask, sx=1.0, sy=1.0, max_pts=MAX_PTS, min_blob_frac=0.1):
    """Largest external blob of a bool/uint8 mask -> (polygon in scaled coords | None, info).
    sx, sy scale mask coords to output coords. info: {area, bbox, multi_blob}."""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = [c for c in cnts if len(c) >= 3 and cv2.contourArea(c) > 0]
    if not cnts:
        return None, {"area": 0.0, "bbox": None, "multi_blob": False}
    cnts.sort(key=cv2.contourArea, reverse=True)
    big = cv2.contourArea(cnts[0])
    multi = any(cv2.contourArea(c) >= min_blob_frac * big for c in cnts[1:])
    ap = simplify(cnts[0], max_pts).astype(np.float64)
    if len(ap) < 3:
        return None, {"area": 0.0, "bbox": None, "multi_blob": multi}
    ap[:, 0] *= sx
    ap[:, 1] *= sy
    poly = [[round(float(x), 1), round(float(y), 1)] for x, y in ap]
    return poly, {"area": round(big * sx * sy, 1), "bbox": poly_bbox(poly), "multi_blob": bool(multi)}


def raster(poly, w, h, scale=1.0):
    m = np.zeros((max(1, int(round(h * scale))), max(1, int(round(w * scale)))), np.uint8)
    pts = (np.asarray(poly, dtype=np.float64) * scale).round().astype(np.int32)
    if len(pts) >= 3:
        cv2.fillPoly(m, [pts], 1)
    return m


def iou(a, b) -> float:
    inter = float(np.logical_and(a, b).sum())
    union = float(np.logical_or(a, b).sum())
    return inter / union if union else 0.0


def _bbox_align(poly, src, dst):
    """Map poly so bbox src -> bbox dst (translation + per-axis scale): motion compensation."""
    sw, sh = max(src[2] - src[0], 1e-6), max(src[3] - src[1], 1e-6)
    dw, dh = max(dst[2] - dst[0], 1e-6), max(dst[3] - dst[1], 1e-6)
    a = np.asarray(poly, dtype=np.float64)
    out = np.empty_like(a)
    out[:, 0] = (a[:, 0] - src[0]) * dw / sw + dst[0]
    out[:, 1] = (a[:, 1] - src[1]) * dh / sh + dst[1]
    return out


def compute_flags(items, W, H, seed_area=None, area_ratio=2.5, center_shift=0.5, min_iou=0.5,
                  tiny_frac=0.002, large_ratio=3.0, edge_px=2):
    """items: temporal list of dicts {fid, polygon|None, bbox, area, is_seed, flags(list, may hold multi_blob)}.
    Adds flags in place; neighbour = adjacent frame on the seed side. Returns items."""
    n = len(items)
    seed_idx = [i for i, it in enumerate(items) if it.get("is_seed")]
    def ref_idx(i):                  # neighbour closer to the nearest seed
        if not seed_idx or i in seed_idx:
            return None
        s = min(seed_idx, key=lambda k: abs(k - i))
        return i - 1 if i > s else i + 1
    if seed_area is None:
        sa = [items[i]["area"] for i in seed_idx if items[i].get("polygon")]
        seed_area = float(np.median(sa)) if sa else None
    for i, it in enumerate(items):
        fl = set(it.get("flags") or [])
        poly = it.get("polygon")
        if not poly or it.get("area", 0) <= 0:
            fl.add("lost")
            it["flags"] = sorted(fl)
            continue
        bb = it["bbox"]
        if it["area"] < tiny_frac * W * H:
            fl.add("tiny")
        if bb[0] <= edge_px or bb[1] <= edge_px or bb[2] >= W - edge_px or bb[3] >= H - edge_px:
            fl.add("edge_touch")
        if seed_area and it["area"] > large_ratio * seed_area:
            fl.add("too_large")
        r = ref_idx(i)
        if r is not None and 0 <= r < n and items[r].get("polygon"):
            pv = items[r]
            ratio = max(it["area"], pv["area"]) / max(min(it["area"], pv["area"]), 1e-6)
            if ratio > area_ratio:
                fl.add("area_jump")
            pc = ((pv["bbox"][0] + pv["bbox"][2]) / 2, (pv["bbox"][1] + pv["bbox"][3]) / 2)
            cc = ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)
            size = max(bb[2] - bb[0], bb[3] - bb[1], 1.0)
            if np.hypot(cc[0] - pc[0], cc[1] - pc[1]) > center_shift * size:
                fl.add("bbox_jump")
            sc = 128.0 / max(W, H)
            a = raster(_bbox_align(pv["polygon"], pv["bbox"], bb), W, H, sc)
            b = raster(poly, W, H, sc)
            it["iou"] = round(iou(a, b), 3)
            if it["iou"] < min_iou:
                fl.add("low_iou")
        it["flags"] = sorted(fl)
    return items


def default_status(flags) -> str:
    return "rejected" if any(f in HARD_FLAGS for f in flags) else "auto"


def validate_polygon(poly, W, H, max_pts=400):
    """Return cleaned polygon (list of [x,y] clipped to frame) or raise ValueError."""
    if not isinstance(poly, list) or not (3 <= len(poly) <= max_pts):
        raise ValueError(f"polygon needs 3..{max_pts} points")
    out = []
    for p in poly:
        if not (isinstance(p, (list, tuple)) and len(p) == 2):
            raise ValueError("polygon points must be [x,y]")
        x, y = float(p[0]), float(p[1])
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValueError("non-finite coordinate")
        out.append([round(min(max(x, 0.0), W), 1), round(min(max(y, 0.0), H), 1)])
    if poly_area(out) < 4.0:
        raise ValueError("polygon area too small")
    return out
