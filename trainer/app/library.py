"""Background photo library (V6): real, empty-ish everyday photos the company reviews and approves (light: numpy + cv2).

Used by the dataset build (app.dsbuild) as paste backgrounds and "nothing here" images (train split only, never
validation). Photos come from Megalith-10m (app.libfetch, a trainer job). They never leave the
trainer: no export, no package, no detector.

Layout (trainer data volume):
  library/index.json        {"version": 1, "photos": {id: record}, "seen": [ids skipped without storing]}
  library/photos/<id>.jpg   long side <= 640, JPEG q85
  library/thumbs/<id>.jpg   long side <= 240 (Backgrounds page grid)
record: {id, state, reason, note, added, reviewed, source, url, page, licence, w, h, bytes, hash, coco, person, checked}
  state   pending  - waiting for review (every new photo; nothing is ever approved automatically)
          approved - used by dataset builds
          rejected - files deleted; the record (hash) stays so the photo is never fetched again
          filtered - rejected by the automatic pre-filter (reason); files kept so a person can look and approve anyway
  coco    COCO labels the pre-filter saw (conf >= 0.3), e.g. ["cup", "keyboard"]: photos with a label similar to a class
          being trained are skipped by builds
The index is shared by the API process (reviews) and the fetch worker (new photos): every change is a read-modify-write
under a lock file + atomic replace."""
import hashlib
import os
import re
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

from .util import now_iso, read_json, write_json_atomic

STATES = ("pending", "approved", "rejected", "filtered")
REVIEW_STATES = ("pending", "approved", "rejected")
ID_RE = re.compile(r"^[0-9a-f]{16}$")
LONG_SIDE = 640
THUMB_SIDE = 240
JPEG_Q = 85
DUP_BITS = 4                     # average-hash Hamming distance <= this = near-duplicate
LICENCE = "CC0 1.0 or Public Domain Mark, as labelled on Flickr (via Megalith-10m)"

# COCO label -> words a trained class may be called. A photo whose COCO labels match a class name being trained is not
# used for that build (it may show the very object, unlabelled = a false "nothing here").
SYNONYMS = {
    "cup": ("cup", "mug", "coffee mug", "tea cup", "teacup", "beaker", "tumbler"),
    "mouse": ("mouse", "computer mouse"),
    "cell phone": ("cell phone", "phone", "mobile", "mobile phone", "smartphone", "cellphone", "iphone", "handy"),
    "bottle": ("bottle", "water bottle", "flask", "thermos"),
    "keyboard": ("keyboard", "computer keyboard"),
    "scissors": ("scissors", "scissor", "shears"),
    "book": ("book", "notebook", "notepad", "booklet", "magazine"),
    "laptop": ("laptop", "notebook computer", "macbook"),
    "remote": ("remote", "remote control", "controller"),
    "tv": ("tv", "television", "monitor", "screen", "display"),
    "wine glass": ("wine glass", "glass"),
    "clock": ("clock", "watch"),
    "vase": ("vase",),
    "bowl": ("bowl",),
    "spoon": ("spoon",),
    "fork": ("fork",),
    "knife": ("knife",),
    "toothbrush": ("toothbrush",),
    "backpack": ("backpack", "bag"),
    "handbag": ("handbag", "bag", "purse"),
}


class LibraryError(Exception):
    def __init__(self, code, msg):
        super().__init__(msg)
        self.code, self.msg = code, msg


def photo_id(key: str) -> str:
    """Stable id of a source photo (its Flickr page / URL)."""
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def _norm_name(s) -> str:
    s = re.sub(r"[_\-.]+", " ", str(s or "").lower())
    s = re.sub(r"\d+$", "", s.strip()).strip()               # pen2 -> pen (numbered duplicates)
    return " ".join(s.split())


def similar_labels(coco, class_names) -> list:
    """COCO labels of a photo that match one of the classes being trained (case-insensitive, word match + SYNONYMS)."""
    hits = []
    names = [_norm_name(n) for n in class_names or []]
    for lab in coco or []:
        lab_n = _norm_name(lab)
        words = set(SYNONYMS.get(lab_n, ())) | {lab_n}
        for n in names:
            if not n:
                continue
            padded = f" {n} "
            if n in words or any(f" {w} " in padded for w in words) or f" {lab_n} " in padded:
                hits.append(lab)
                break
    return hits


# ---------------- image helpers / automatic pre-filter (cheap heuristics) ----------------
def ahash(img) -> int:
    """64-bit average hash (8x8 grey, > mean)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = cv2.resize(g, (8, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
    bits = (s > s.mean()).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(int(a) ^ int(b)).count("1")


def near_duplicate(h: int, hashes, max_bits=DUP_BITS) -> bool:
    if not len(hashes):
        return False
    arr = np.asarray(list(hashes), dtype=np.uint64)
    x = np.bitwise_xor(arr, np.uint64(h))
    bits = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
    return bool((bits <= max_bits).any())


def shape_reason(w, h, min_short=320, max_aspect=2.0):
    """'too small' / 'extreme aspect ratio' or None (checked on the original size)."""
    if min(w, h) < min_short:
        return f"too small ({w}x{h})"
    if max(w, h) / max(min(w, h), 1) > max_aspect:
        return f"extreme aspect ratio ({w}x{h})"
    return None


def graphic_reason(img):
    """Screenshot / drawing / text page / black-and-white heuristics on a photo (BGR, long side <= 640). None = looks
    like a colour photo. Deliberately conservative: a filtered photo can still be approved by hand."""
    H, W = img.shape[:2]
    s = cv2.resize(img, (160, max(1, round(160 * H / W)))) if W >= H else cv2.resize(img, (max(1, round(160 * W / H)), 160))
    hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
    if float(hsv[..., 1].mean()) < 12:
        return "black and white"
    q = (s >> 3).astype(np.int32)
    uniq = len(np.unique(q[..., 0] * 1024 + q[..., 1] * 32 + q[..., 2]))
    if uniq < 150:
        return f"few colours ({uniq}): graphic or drawing"
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    k = np.ones((3, 3), np.uint8)
    rng_ = cv2.dilate(g, k).astype(np.int16) - cv2.erode(g, k).astype(np.int16)
    flat = (rng_ <= 1) & (g > 4) & (g < 251)
    if float(flat.mean()) > 0.4:
        return "large flat areas: screenshot or graphic"
    edges = cv2.Canny(g, 100, 200)
    hist = np.bincount((g >> 3).ravel(), minlength=32)
    top2 = float(np.sort(hist)[-2:].sum()) / g.size
    if float((edges > 0).mean()) > 0.1 and top2 > 0.5:
        return "text-like (high-contrast strokes on a plain background)"
    return None


def downscale(img, side=LONG_SIDE):
    h, w = img.shape[:2]
    s = min(1.0, side / max(h, w))
    if s < 1:
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return img


def encode_jpeg(img, q=JPEG_Q) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    if not ok:
        raise ValueError("JPEG encode failed")
    return buf.tobytes()


def cover(img, W, H, rng=None):
    """Crop the photo to the W:H aspect (random position if rng, else centred), resize to W x H, random mirror."""
    h, w = img.shape[:2]
    if w * H > h * W:                      # too wide: crop width
        cw, ch = max(1, round(h * W / H)), h
    else:
        cw, ch = w, max(1, round(w * H / W))
    x0 = int(rng.integers(0, w - cw + 1)) if rng is not None else (w - cw) // 2
    y0 = int(rng.integers(0, h - ch + 1)) if rng is not None else (h - ch) // 2
    out = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (W, H), interpolation=cv2.INTER_AREA if cw > W else cv2.INTER_LINEAR)
    if rng is not None and rng.random() < 0.5:
        out = out[:, ::-1]
    return np.ascontiguousarray(out)


# ---------------- the index ----------------
class Library:
    def __init__(self, data_dir: Path, lock_timeout=20.0, stale_lock_s=60.0):
        self.root = Path(data_dir) / "library"
        self.photos = self.root / "photos"
        self.thumbs = self.root / "thumbs"
        self.index_path = self.root / "index.json"
        self.lock_timeout, self.stale_lock_s = lock_timeout, stale_lock_s
        self._tlock = threading.RLock()
        self._cache = None              # (mtime_ns, size, data)

    # ---- storage ----
    def ensure(self):
        self.photos.mkdir(parents=True, exist_ok=True)
        self.thumbs.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _locked(self):
        """Cross-process lock (API process + fetch worker): O_EXCL lock file; a lock older than stale_lock_s is broken."""
        with self._tlock:
            self.root.mkdir(parents=True, exist_ok=True)
            lp = self.root / ".lock"
            t0 = time.time()
            while True:
                try:
                    fd = os.open(str(lp), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    break
                except FileExistsError:
                    try:
                        if time.time() - lp.stat().st_mtime > self.stale_lock_s:
                            lp.unlink()
                            continue
                    except OSError:
                        continue
                    if time.time() - t0 > self.lock_timeout:
                        raise LibraryError(503, "the photo library is busy, try again")
                    time.sleep(0.02)
            try:
                yield
            finally:
                os.close(fd)
                try:
                    lp.unlink()
                except OSError:
                    pass

    def _read(self) -> dict:
        try:
            st = self.index_path.stat()
        except OSError:
            return {"version": 1, "photos": {}, "seen": []}
        key = (st.st_mtime_ns, st.st_size)
        if self._cache and self._cache[0] == key:
            return self._cache[1]
        d = read_json(self.index_path)
        if not isinstance(d, dict) or not isinstance(d.get("photos"), dict):
            d = {"version": 1, "photos": {}, "seen": []}
        d.setdefault("seen", [])
        self._cache = (key, d)
        return d

    def _write(self, d):
        d["updated"] = now_iso()
        write_json_atomic(self.index_path, d)
        self._cache = None

    def index(self) -> dict:
        with self._tlock:
            return self._read()

    def photo_path(self, pid):
        return self.photos / f"{pid}.jpg"

    def thumb_path(self, pid):
        return self.thumbs / f"{pid}.jpg"

    # ---- queries ----
    def counts(self) -> dict:
        ph = self.index()["photos"]
        c = {s: 0 for s in STATES}
        for r in ph.values():
            c[r.get("state", "pending")] = c.get(r.get("state", "pending"), 0) + 1
        c["unchecked"] = sum(1 for r in ph.values() if r.get("state") == "pending" and not r.get("checked"))
        return c

    def list(self, state=None, page=0, per_page=60) -> dict:
        ph = self.index()["photos"]
        rows = [r for r in ph.values() if state in (None, "", "all") and r.get("state") != "rejected" or r.get("state") == state]
        rows.sort(key=lambda r: (r.get("added") or "", r["id"]), reverse=True)
        total = len(rows)
        pages = max(1, -(-total // per_page))
        page = min(max(0, int(page)), pages - 1)
        out = [dict(r) for r in rows[page * per_page:(page + 1) * per_page]]
        return {"photos": out, "total": total, "page": page, "pages": pages, "per_page": per_page}

    def known_ids(self) -> set:
        d = self.index()
        return set(d["photos"]) | set(d.get("seen") or [])

    def hashes(self) -> list:
        return [int(r["hash"], 16) for r in self.index()["photos"].values() if r.get("hash")]

    def approved(self, class_names=()) -> dict:
        """Approved photos for a build, sorted by id, minus photos whose COCO labels are similar to a class being trained.
        -> {ids, skipped_similar, approved}"""
        ph = self.index()["photos"]
        ids, similar, n_app = [], 0, 0
        for pid in sorted(ph):
            r = ph[pid]
            if r.get("state") != "approved":
                continue
            n_app += 1
            if similar_labels(r.get("coco"), class_names):
                similar += 1
                continue
            if self.photo_path(pid).is_file():
                ids.append(pid)
        return {"ids": ids, "skipped_similar": similar, "approved": n_app}

    def load(self, pid):
        """Decoded photo (BGR) or None (missing / deleted meanwhile)."""
        if not ID_RE.match(pid or ""):
            return None
        return cv2.imread(str(self.photo_path(pid)))

    # ---- changes ----
    def add(self, items, seen=()):
        """items: [{"record": {...}, "photo": jpeg bytes, "thumb": jpeg bytes}]. Files first, then one index update."""
        self.ensure()
        for it in items:
            pid = it["record"]["id"]
            for p, data in ((self.photo_path(pid), it["photo"]), (self.thumb_path(pid), it["thumb"])):
                tmp = p.with_name(f".{p.name}.tmp")
                tmp.write_bytes(data)
                os.replace(tmp, p)
        with self._locked():
            d = dict(self._read())
            d["photos"] = dict(d["photos"])
            for it in items:
                d["photos"][it["record"]["id"]] = it["record"]
            if seen:
                d["seen"] = sorted(set(d.get("seen") or []) | set(seen))
            self._write(d)

    def _drop_files(self, pid):
        for p in (self.photo_path(pid), self.thumb_path(pid)):
            try:
                p.unlink()
            except OSError:
                pass

    def review(self, ids, state) -> dict:
        """Set state (pending / approved / rejected) of photos. Rejected photos lose their files (record + hash stay).
        Rejected photos cannot come back (their files are gone) -> listed in `skipped`."""
        if state not in REVIEW_STATES:
            raise LibraryError(422, f"state must be one of {', '.join(REVIEW_STATES)}")
        changed, skipped, missing = [], [], []
        with self._locked():
            d = dict(self._read())
            ph = d["photos"] = dict(d["photos"])
            now = now_iso()
            for pid in dict.fromkeys(ids):
                r = ph.get(pid)
                if r is None:
                    missing.append(pid)
                    continue
                if r.get("state") == "rejected" and state != "rejected":
                    skipped.append(pid)
                    continue
                if r.get("state") == state:
                    continue
                r = dict(r, state=state, reviewed=now)
                if state == "rejected":
                    r.pop("coco", None)
                    r["bytes"] = 0
                ph[pid] = r
                changed.append(pid)
            if changed:
                self._write(d)
        if state == "rejected":
            for pid in changed:
                self._drop_files(pid)
        return {"changed": changed, "skipped": skipped, "missing": missing}

    def reject_filtered(self) -> int:
        ids = [pid for pid, r in self.index()["photos"].items() if r.get("state") == "filtered"]
        return len(self.review(ids, "rejected")["changed"]) if ids else 0

    def cleanup_orphans(self) -> int:
        """Files without an index record (a fetch job killed between writing files and the index): removed."""
        known = set(self.index()["photos"])
        n = 0
        for d in (self.photos, self.thumbs):
            for p in d.glob("*") if d.is_dir() else []:
                if p.stem not in known or p.name.startswith("."):
                    try:
                        p.unlink()
                        n += 1
                    except OSError:
                        pass
        return n
