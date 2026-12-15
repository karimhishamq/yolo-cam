"""Offline copy-paste augmentation primitives (cv2 + numpy only, deterministic given the rng)."""
import math

import cv2
import numpy as np

from . import geom


def make_cutout(img, poly, erode_px=2, feather=1.5, margin=6):
    """Cut an object out of a frame by its polygon. Returns dict(rgb, alpha(float 0..1), mask(uint8), poly(local, float))."""
    H, W = img.shape[:2]
    p = np.asarray(poly, dtype=np.float64)
    x0, y0 = max(0, int(p[:, 0].min()) - margin), max(0, int(p[:, 1].min()) - margin)
    x1, y1 = min(W, int(math.ceil(p[:, 0].max())) + margin), min(H, int(math.ceil(p[:, 1].max())) + margin)
    crop = img[y0:y1, x0:x1].copy()
    local = p - np.array([x0, y0])
    m = np.zeros(crop.shape[:2], np.uint8)
    cv2.fillPoly(m, [local.round().astype(np.int32)], 1)
    if erode_px > 0:
        m = cv2.erode(m, np.ones((3, 3), np.uint8), iterations=erode_px)
    alpha = cv2.GaussianBlur(m.astype(np.float32), (0, 0), feather) if feather > 0 else m.astype(np.float32)
    alpha = np.clip(alpha * (cv2.dilate(m, np.ones((3, 3), np.uint8)) > 0), 0, 1)
    return {"rgb": crop, "alpha": alpha, "mask": m, "poly": local}


def jitter_colors(rgb, rng, hsv=True, contrast=(0.75, 1.3), brightness=25, hue=8, sat=(0.7, 1.3)):
    out = rgb.astype(np.float32)
    out = out * rng.uniform(*contrast) + rng.uniform(-brightness, brightness)
    out = np.clip(out, 0, 255).astype(np.uint8)
    if hsv:
        h = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        h[..., 0] = (h[..., 0] + rng.uniform(-hue, hue)) % 180
        h[..., 1] = np.clip(h[..., 1] * rng.uniform(*sat), 0, 255)
        out = cv2.cvtColor(h.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out


def affine_matrix(cw, ch, scale, angle_deg, flip, cx, cy):
    """3x3: cutout coords -> canvas coords (flip about the cutout centre, rotate, scale, move centre to (cx,cy))."""
    T0 = np.array([[1, 0, -cw / 2], [0, 1, -ch / 2], [0, 0, 1]], np.float64)
    F = np.array([[-1 if flip else 1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float64)
    a = math.radians(angle_deg)
    Rm = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]], np.float64)
    S = np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]], np.float64)
    T1 = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], np.float64)
    return T1 @ S @ Rm @ F @ T0


def transform_polygon(poly, M):
    a = np.asarray(poly, dtype=np.float64)
    h = np.hstack([a, np.ones((len(a), 1))]) @ M.T
    return h[:, :2]


def place(cut, canvas_wh, scale, angle, flip, cx, cy):
    """Warp a cutout onto a full-canvas layer. Returns (rgb HxWx3 uint8, alpha HxW float, mask HxW bool, transformed poly)."""
    W, H = canvas_wh
    ch, cw = cut["rgb"].shape[:2]
    M = affine_matrix(cw, ch, scale, angle, flip, cx, cy)
    A = M[:2]
    rgb = cv2.warpAffine(cut["rgb"], A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    alpha = cv2.warpAffine(cut["alpha"], A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = cv2.warpAffine(cut["mask"].astype(np.float32), A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) > 0.5
    return rgb, alpha, mask, transform_polygon(cut["poly"], M)


def synthetic_bg(rng, W, H):
    kind = rng.integers(0, 4)
    def col():
        return rng.integers(20, 235, 3).astype(np.float32)
    if kind == 0:     # linear gradient
        a, b = col(), col()
        ang = rng.uniform(0, math.pi)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        t = (xx * math.cos(ang) + yy * math.sin(ang))
        t = (t - t.min()) / max(t.max() - t.min(), 1e-6)
        img = a[None, None] * (1 - t[..., None]) + b[None, None] * t[..., None]
    elif kind == 1:   # low-frequency colour noise
        small = rng.random((rng.integers(3, 8), rng.integers(3, 8), 3)).astype(np.float32)
        img = cv2.resize(small, (W, H), interpolation=cv2.INTER_CUBIC) * 255
    elif kind == 2:   # blocks / table-like panels
        img = np.empty((H, W, 3), np.float32)
        img[:] = col()
        for _ in range(rng.integers(2, 6)):
            x0, y0 = rng.integers(0, W - 20), rng.integers(0, H - 20)
            x1, y1 = min(W, x0 + rng.integers(40, W)), min(H, y0 + rng.integers(40, H))
            img[y0:y1, x0:x1] = col()
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(1, 6))
    else:             # radial vignette
        a, b = col(), col()
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        cx, cy = rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.8) * H
        t = np.sqrt(((xx - cx) / W) ** 2 + ((yy - cy) / H) ** 2)
        t = np.clip(t / t.max(), 0, 1)
        img = a[None, None] * (1 - t[..., None]) + b[None, None] * t[..., None]
    img = img + rng.normal(0, rng.uniform(1, 8), img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def clean_background(img, poly, rng, min_frac=0.15, pad=0.08):
    """Crop a region of the frame that does not contain the object (strip beside the dilated bbox) and resize to the frame size.
    Returns None if no strip is large enough."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = geom.poly_bbox(poly)
    px, py = pad * W, pad * H
    x0, y0, x1, y1 = max(0, x0 - px), max(0, y0 - py), min(W, x1 + px), min(H, y1 + py)
    cands = []        # (area_frac, kind)
    if x0 > 0:
        cands.append(((x0 / W) ** 2, "left"))
    if W - x1 > 0:
        cands.append((((W - x1) / W) ** 2, "right"))
    if y0 > 0:
        cands.append(((y0 / H) ** 2, "top"))
    if H - y1 > 0:
        cands.append((((H - y1) / H) ** 2, "bottom"))
    if not cands:
        return None
    cands.sort(reverse=True)
    frac, kind = cands[0]
    if frac < min_frac:
        return None
    s = math.sqrt(frac) * rng.uniform(0.85, 1.0)         # crop size as a fraction of the frame
    cw, chh = max(8, int(W * s)), max(8, int(H * s))
    if kind == "left":
        xa, xb, ya, yb = 0, int(x0), 0, H
    elif kind == "right":
        xa, xb, ya, yb = int(x1), W, 0, H
    elif kind == "top":
        xa, xb, ya, yb = 0, W, 0, int(y0)
    else:
        xa, xb, ya, yb = 0, W, int(y1), H
    cw, chh = min(cw, xb - xa), min(chh, yb - ya)
    cx = int(rng.integers(xa, max(xa, xb - cw) + 1))
    cy = int(rng.integers(ya, max(ya, yb - chh) + 1))
    crop = img[cy:cy + chh, cx:cx + cw]
    out = cv2.resize(crop, (W, H), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.5:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


def _distractor(canvas, pool, rng, ref_size):
    """Paste a random patch (from a pool image) as a partial occluder; returns its bool mask."""
    H, W = canvas.shape[:2]
    src = pool[int(rng.integers(0, len(pool)))]
    s = rng.uniform(0.2, 0.5) * ref_size
    pw, ph = max(6, int(s * rng.uniform(0.6, 1.4))), max(6, int(s * rng.uniform(0.6, 1.4)))
    pw, ph = min(pw, W - 2), min(ph, H - 2)
    sx, sy = int(rng.integers(0, max(1, src.shape[1] - pw))), int(rng.integers(0, max(1, src.shape[0] - ph)))
    patch = cv2.resize(src[sy:sy + ph, sx:sx + pw], (pw, ph))
    px, py = int(rng.integers(0, W - pw)), int(rng.integers(0, H - ph))
    m = np.zeros((ph, pw), np.float32)
    if rng.random() < 0.5:
        m[:] = 1
    else:
        cv2.ellipse(m, (pw // 2, ph // 2), (pw // 2, ph // 2), 0, 0, 360, 1, -1)
    a = cv2.GaussianBlur(m, (0, 0), 1.5)[..., None]
    roi = canvas[py:py + ph, px:px + pw].astype(np.float32)
    canvas[py:py + ph, px:px + pw] = np.clip(roi * (1 - a) + patch.astype(np.float32) * a, 0, 255).astype(np.uint8)
    full = np.zeros((H, W), bool)
    full[py:py + ph, px:px + pw] = m > 0.5
    return full


# ---------------- realistic pasting (V5) ----------------
def feather_alpha(alpha, width):
    """Soft edge for a pasted object: the alpha is Gaussian-blurred (sigma = width/2) and the result may only LOWER it
    (min with the original). The edge ramp therefore grows inward by ~width px and never reaches further out than the
    original paste, so no source-frame background leaks in as a halo. The label polygon is unaffected."""
    a = np.asarray(alpha, np.float32)
    if width <= 0 or not (a > 0).any():
        return a
    ys, xs = np.nonzero(a > 0)
    pad = int(math.ceil(2 * width)) + 2
    y0, y1 = max(0, ys.min() - pad), min(a.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(a.shape[1], xs.max() + pad + 1)
    roi = a[y0:y1, x0:x1]
    out = a.copy()
    out[y0:y1, x0:x1] = np.minimum(roi, cv2.GaussianBlur(roi, (0, 0), width / 2))
    return out


def region_box(cx, cy, hw, hh, W, H, grow=1.6):
    """Background region around a paste location (the object's box grown by `grow`), clipped: (x0, y0, x1, y1)."""
    x0, x1 = int(max(0, cx - hw * grow)), int(min(W, cx + hw * grow))
    y0, y1 = int(max(0, cy - hh * grow)), int(min(H, cy + hh * grow))
    return x0, y0, max(x1, x0 + 1), max(y1, y0 + 1)


def match_colors(rgb, obj_mask, ref, strength, max_shift=(35.0, 12.0, 12.0), std_range=(0.7, 1.4)):
    """Move the object's LAB mean/std a fraction `strength` toward the reference (local background) statistics.
    Lighting/colour cast only: mean shifts are capped (L 35, a/b 12 of 255) and contrast changes stay within std_range,
    so a white pen on a dark table gets darker, but never turns into the table."""
    if strength <= 0 or obj_mask.sum() < 16 or ref.size < 48:
        return rgb
    lab = cv2.cvtColor(rgb, cv2.COLOR_BGR2LAB).astype(np.float32)
    rl = cv2.cvtColor(np.ascontiguousarray(ref), cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    px = lab[obj_mask > 0]
    mo, so = px.mean(0), px.std(0) + 1e-3
    mb, sb = rl.mean(0), rl.std(0) + 1e-3
    shift = np.clip(strength * (mb - mo), -np.asarray(max_shift), np.asarray(max_shift))
    ratio = np.clip(1 + strength * (sb / so - 1), *std_range)
    ratio[1:] = np.clip(ratio[1:], 0.85, 1.15)                 # colour channels: keep the object's own saturation
    lab = (lab - mo) * ratio + mo + shift
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def cast_shadow(canvas, mask, rng, opacity=None):
    """Darken a blurred, squashed, slightly offset copy of the object mask (soft contact shadow) on a float canvas, in place.
    Returns the shadow alpha (HxW float) so callers/tests can see where it fell."""
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    if len(ys) < 16:
        return np.zeros((H, W), np.float32)
    size = math.sqrt(len(ys))
    bottom = float(ys.max())
    sy = rng.uniform(0.55, 0.9)                                # squash toward the object's bottom edge
    shear = rng.uniform(-0.35, 0.35)
    dx = rng.uniform(-0.12, 0.12) * size
    dy = rng.uniform(0.03, 0.12) * size
    A = np.float32([[1, shear * sy, dx - shear * sy * bottom], [0, sy, bottom * (1 - sy) + dy]])
    sh = cv2.warpAffine(mask.astype(np.float32), A, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    sh = cv2.GaussianBlur(sh, (0, 0), max(1.0, rng.uniform(0.04, 0.1) * size))
    op = rng.uniform(0.15, 0.4) if opacity is None else opacity
    sh = np.clip(sh, 0, 1) * op
    canvas *= (1 - sh)[..., None]
    return sh


def _realistic_layer(canvas, cut, rgb_in, rng_fx, aug, s, ang, flip, cx, cy, hw, hh):
    """Realistic version of one paste: colour match (before the HSV jitter, done by the caller via rgb_in(...)), shadow,
    feathered alpha. Returns (rgb_full, alpha, mask, poly_t) like place()."""
    H, W = canvas.shape[:2]
    rgb = cut["rgb"]
    cm = float(aug.get("color_match", 0.6))
    if cm > 0:
        x0, y0, x1, y1 = region_box(cx, cy, hw, hh, W, H)
        ref = np.clip(canvas[y0:y1, x0:x1], 0, 255).astype(np.uint8)
        rgb = match_colors(rgb, cut["mask"], ref, cm * rng_fx.uniform(0.5, 1.0))
    rgb = rgb_in(rgb)                                          # the existing colour jitter (main rng: same draws as before)
    rgb_full, alpha, mask, poly_t = place({**cut, "rgb": rgb}, (W, H), s, ang, flip, cx, cy)
    if rng_fx.random() < float(aug.get("shadow_prob", 0.35)):
        cast_shadow(canvas, mask, rng_fx)
    fp = float(aug.get("feather_px", 4.0))
    if fp > 0 and mask.any():
        size = math.sqrt(float(mask.sum()))
        width = max(1.0, fp * min(1.0, max(0.25, size / 80.0)) * rng_fx.uniform(0.6, 1.0))
        alpha = feather_alpha(alpha, width)
    return rgb_full, alpha, mask, poly_t


def compose(bg, cutouts, rng, aug, bg_pool=None, min_vis=0.55, tries=6, rng_fx=None):
    """Paste cutouts (list of dicts with 'cut' and 'cls') onto bg with random transforms.
    Returns (image uint8, labels [(cls, polygon_px)], info) or None if no valid placement.
    aug["realistic_paste"] (default off for raw dicts; norm_aug turns it on): feathered edges, colour/lighting match and
    a soft shadow, drawn from `rng_fx` (default: a stream split off `rng`), so placements/labels drawn from `rng` stay the
    same as without it. Labels always come from the (unfeathered) object mask, as before."""
    H, W = bg.shape[:2]
    lo, hi = aug["scale_range"]
    real = bool(aug.get("realistic_paste", False))
    if real and rng_fx is None:
        rng_fx = np.random.default_rng(int(rng.integers(0, 2 ** 63 - 1)))
    for _ in range(tries):
        canvas = bg.astype(np.float32).copy()
        layers = []
        for c in cutouts:
            cut = c["cut"]
            ch, cw = cut["rgb"].shape[:2]
            s = rng.uniform(lo, hi)
            ang = rng.uniform(-aug["rotate_deg"], aug["rotate_deg"])
            flip = bool(aug["flip"] and rng.random() < 0.5)
            ext = max(cw, ch) * s * (1 + abs(math.sin(math.radians(ang))) * 0.5)
            lim = 0.95 * min(W, H)
            if ext > lim:
                s *= lim / ext
            hw, hh = cw * s * 0.5 * 1.15, ch * s * 0.5 * 1.15
            cx = rng.uniform(min(hw * 0.8, W / 2), max(W - hw * 0.8, W / 2))
            cy = rng.uniform(min(hh * 0.8, H / 2), max(H - hh * 0.8, H / 2))
            if real:
                rgb_full, alpha, mask, poly_t = _realistic_layer(canvas, cut, lambda x: jitter_colors(x, rng, hsv=aug["hsv"]), rng_fx,
                                                                 aug, s, ang, flip, cx, cy, hw, hh)
            else:
                rgb = jitter_colors(cut["rgb"], rng, hsv=aug["hsv"])
                rgb_full, alpha, mask, poly_t = place({**cut, "rgb": rgb}, (W, H), s, ang, flip, cx, cy)
            canvas = canvas * (1 - alpha[..., None]) + rgb_full.astype(np.float32) * alpha[..., None]
            layers.append({"mask": mask, "poly": poly_t, "cls": c["cls"], "area": geom.poly_area(poly_t)})
        img = np.clip(canvas, 0, 255).astype(np.uint8)
        occl = [np.zeros((H, W), bool) for _ in layers]
        later = np.zeros((H, W), bool)
        for i in range(len(layers) - 1, -1, -1):          # later layers occlude earlier ones
            occl[i] = later.copy()
            later |= layers[i]["mask"]
        if bg_pool and rng.random() < aug.get("distractor_prob", 0.25):
            ref = max(max(c["cut"]["rgb"].shape[:2]) for c in cutouts)
            d = _distractor(img, bg_pool, rng, ref)
            occl = [o | d for o in occl]
        labels, ok = [], True
        for L, o in zip(layers, occl):
            vis = L["mask"] & ~o
            if L["area"] <= 0 or vis.sum() < min_vis * L["area"] or vis.sum() < 64:
                ok = False
                break
            poly, info = geom.mask_to_polygon(vis, 1.0, 1.0, max_pts=100)
            if poly is None:
                ok = False
                break
            labels.append((L["cls"], poly))
        if ok:
            return img, labels, {"layers": len(layers)}
    return None


def finish_image(img, rng, aug):
    """Global photometric degradation shared by object and background (blur, noise); JPEG quality returned for the encoder."""
    out = img
    if rng.random() < 0.4 and aug["blur_max"] > 0:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, aug["blur_max"]))
    if rng.random() < 0.5 and aug["noise_max"] > 0:
        out = np.clip(out.astype(np.float32) + rng.normal(0, rng.uniform(1, aug["noise_max"]), out.shape), 0, 255).astype(np.uint8)
    q = int(rng.integers(aug["jpeg_quality"][0], aug["jpeg_quality"][1] + 1))
    return out, q


def draw_labels(img, labels, color_by_cls=((0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 128, 0), (0, 128, 255))):
    out = img.copy()
    for cls, poly in labels:
        pts = np.asarray(poly, np.float64).round().astype(np.int32)
        cv2.polylines(out, [pts], True, color_by_cls[cls % len(color_by_cls)], 2)
    return out
