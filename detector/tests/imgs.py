"""Synthetic frame helpers shared by the pipeline tests."""
import cv2
import numpy as np


def frame(seed=0, w=320, h=240, obj=(160, 120), ax=40, ay=60, color=(30, 200, 240), bg=None, blur=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h // 16 + 1, w // 16 + 1, 3)).astype(np.uint8) if bg is None else None
    img = cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC) if bg is None else np.full((h, w, 3), bg, np.uint8)
    img = (img.astype(np.float32) * 0.5 + rng.normal(0, 6, img.shape) + 60).clip(0, 255).astype(np.uint8)
    if obj:
        cv2.ellipse(img, obj, (ax, ay), 0, 0, 360, color, -1)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)
    return img


def ellipse_poly(cx, cy, ax, ay, n=32):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return [[float(cx + ax * np.cos(t)), float(cy + ay * np.sin(t))] for t in a]


def jpeg(img, q=90):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes()
