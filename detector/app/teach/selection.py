"""Frame selection: drop blurry / badly exposed / near-duplicate frames, then pick the most diverse ones.
cv2 + numpy only. Runs inside the 'select' worker job (also unit-testable on synthetic frames)."""
import shutil
from pathlib import Path

import cv2
import numpy as np

from .util import read_json, write_json_atomic

DEFAULTS = {"target_min": 60, "target_max": 100, "target": None, "blur_rel": 0.4, "min_sharpness": 0.0,
            "dark_mean": 25, "bright_mean": 235, "clip_frac": 0.5, "dup_thumb": 0.02, "dup_hist": 0.04,
            "time_weight": 0.5, "min_keep": 20}
THUMB_PX = 160


def params_with_defaults(p=None):
    out = dict(DEFAULTS)
    out.update({k: v for k, v in (p or {}).items() if k in DEFAULTS and v is not None})
    return out


def analyze_image(img):
    """Compact per-frame features from a BGR image."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (320, max(1, round(320 * h / w))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    clip = float(((gray < 8) | (gray > 247)).mean())
    col = cv2.resize(small, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten()
    hist = (hist / max(hist.sum(), 1.0)).astype(np.float32)
    return {"sharp": sharp, "mean": float(gray.mean()), "clip": clip, "col": col, "hist": hist}


def d_thumb(a, b):
    return float(np.sqrt(np.mean((a["col"] - b["col"]) ** 2)))


def d_hist(a, b):
    return float(0.5 * np.abs(a["hist"] - b["hist"]).sum())


def distance(a, b, wt):
    return d_thumb(a, b) * 2.0 + d_hist(a, b) * 0.7 + wt * abs(a["tn"] - b["tn"])


def select(infos, prm):
    """infos: temporal list of dicts {fid, t, sharp, mean, clip, col, hist}. Returns (selected idx list, reasons{fid:reason}, div{fid})."""
    prm = params_with_defaults(prm)
    n = len(infos)
    reasons = {}
    t = np.array([i.get("t") if i.get("t") is not None else k for k, i in enumerate(infos)], dtype=np.float64)
    span = max(t.max() - t.min(), 1e-9)
    for k, i in enumerate(infos):
        i["tn"] = float((t[k] - t.min()) / span) if n > 1 else 0.0
    med = float(np.median([i["sharp"] for i in infos])) if infos else 0.0
    # 1) exposure + blur
    cand = []
    for k, i in enumerate(infos):
        if i["mean"] < prm["dark_mean"] or i["mean"] > prm["bright_mean"] or i["clip"] > prm["clip_frac"]:
            reasons[i["fid"]] = "exposure"
        elif i["sharp"] < prm["blur_rel"] * med or i["sharp"] < prm["min_sharpness"]:
            reasons[i["fid"]] = "blur"
        else:
            cand.append(k)
    # 2) near-duplicates vs last kept (keep the sharper of a pair)
    kept = []
    for k in cand:
        if kept:
            p = infos[kept[-1]]
            if d_thumb(p, infos[k]) < prm["dup_thumb"] and d_hist(p, infos[k]) < prm["dup_hist"]:
                if infos[k]["sharp"] > p["sharp"]:
                    reasons[p["fid"]] = "duplicate"
                    kept[-1] = k
                else:
                    reasons[infos[k]["fid"]] = "duplicate"
                continue
        kept.append(k)
    # never end up with (almost) nothing: add back best dropped frames
    if len(kept) < min(prm["min_keep"], n):
        rest = sorted((k for k in range(n) if k not in kept), key=lambda k: -infos[k]["sharp"])
        for k in rest[: min(prm["min_keep"], n) - len(kept)]:
            reasons.pop(infos[k]["fid"], None)
            kept.append(k)
        kept.sort()
    # 3) diversity (farthest-point sampling, both temporal ends first)
    m = len(kept)
    want = prm["target"] or int(min(max(round(0.7 * m), prm["target_min"]), prm["target_max"]))
    want = int(min(max(want, 1), m))
    div = {}
    if want >= m:
        chosen = list(kept)
    else:
        chosen = [kept[0], kept[-1]] if want >= 2 else [kept[0]]
        mind = np.full(m, np.inf)
        pos = {k: j for j, k in enumerate(kept)}
        for c in chosen:
            for j, k in enumerate(kept):
                mind[j] = min(mind[j], distance(infos[c], infos[k], prm["time_weight"]))
        while len(chosen) < want:
            j = int(np.argmax(mind))
            c = kept[j]
            div[infos[c]["fid"]] = round(float(mind[j]), 4)
            chosen.append(c)
            for jj, k in enumerate(kept):
                mind[jj] = min(mind[jj], distance(infos[c], infos[k], prm["time_weight"]))
            mind[pos[c]] = -1
        chosen.sort()
    for k in kept:
        if k not in chosen:
            reasons[infos[k]["fid"]] = "diversity"
    return chosen, reasons, div


def run_selection(sdir: Path, params=None, progress=lambda done, total, phase=None: None):
    """Full job body on a session directory. Writes selected/, thumbs/, selection.json. Returns counts."""
    prm = params_with_defaults(params)
    idx = read_json(sdir / "raw" / "index.json", [])
    total = len(idx)
    infos = []
    for n, r in enumerate(idx):
        img = cv2.imread(str(sdir / "raw" / f"{r['fid']}.jpg"))
        if img is None:
            continue
        a = analyze_image(img)
        a.update(fid=r["fid"], t=r.get("t_client_ms"), w=img.shape[1], h=img.shape[0])
        infos.append(a)
        progress(n + 1, total + 1, "analysing frames")
    chosen, reasons, div = select(infos, prm)
    for sub in ("selected", "thumbs", "labels"):
        shutil.rmtree(sdir / sub, ignore_errors=True)
    for sub in ("selected", "thumbs"):
        (sdir / sub).mkdir()
    (sdir / "seeds.json").unlink(missing_ok=True)
    sel_idx = []
    for k in chosen:
        i = infos[k]
        shutil.copy(sdir / "raw" / f"{i['fid']}.jpg", sdir / "selected" / f"{i['fid']}.jpg")
        img = cv2.imread(str(sdir / "selected" / f"{i['fid']}.jpg"))
        s = THUMB_PX / max(img.shape[:2])
        th = cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(sdir / "thumbs" / f"{i['fid']}.jpg"), th, [cv2.IMWRITE_JPEG_QUALITY, 80])
        sel_idx.append({"fid": i["fid"], "t_client_ms": i["t"], "sharpness": round(i["sharp"], 2),
                        "diversity": div.get(i["fid"]), "w": i["w"], "h": i["h"]})
    write_json_atomic(sdir / "selected" / "index.json", sel_idx)
    cnt = {"captured": len(infos), "dropped_blur": 0, "dropped_exposure": 0, "dropped_dup": 0, "dropped_diversity": 0,
           "selected": len(chosen)}
    for v in reasons.values():
        key = {"blur": "dropped_blur", "exposure": "dropped_exposure", "duplicate": "dropped_dup", "diversity": "dropped_diversity"}[v]
        cnt[key] += 1
    frames = [{"fid": i["fid"], "t": i["t"], "sharpness": round(i["sharp"], 2), "mean": round(i["mean"], 1),
               "status": "selected" if k in chosen else "dropped", "reason": reasons.get(i["fid"])} for k, i in enumerate(infos)]
    write_json_atomic(sdir / "selection.json", {"params": prm, "counts": cnt, "frames": frames,
                                               "median_sharpness": round(float(np.median([i["sharp"] for i in infos])), 2) if infos else 0})
    progress(total + 1, total + 1, "done")
    return cnt
