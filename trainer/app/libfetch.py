"""Fetch candidate background photos from Megalith-10m into the library (trainer job `library`; app.worker runs it).

Source: https://huggingface.co/datasets/madebyollin/megalith-10m - ~9.6 M Flickr photos labelled CC0 / Public Domain
Mark, distributed as a list of URLs. Rows are read through the Hugging Face datasets-server JSON API (no parquet, no
new library): GET /rows?dataset=madebyollin/megalith-10m&config=default&split=megalith&offset=N&length=<=100 ->
{"rows": [{"row_idx", "row": {"url", "url_highres", "url_source"}}], "num_rows_total"}. `url` = Flickr 500 px,
`url_highres` = 1024 px (_b), `url_source` = the Flickr photo page. Random offsets across the whole list.

Per candidate: download (url_highres, falling back to url; *.staticflickr.com only, timeout, size cap, limited
retries, <= 4 at a time) -> JPEG/PNG only (magic bytes + full decode) -> original short side >= 320 and aspect <= 2
-> long side <= 640, JPEG q85 + 240 px thumbnail -> near-duplicate check (average hash vs every library photo, rejected
included) -> screenshot / drawing / text / black-and-white heuristics -> COCO detector (people + labels).
Skipped candidates (broken, too small, duplicate...) are not stored (their id goes to `seen`); photos the pre-filter
rejects are stored as `filtered` with the reason; the rest are `pending` (nothing is ever approved automatically).
If the person check fails or is unavailable, photos stay `pending` with a note - never approved, never `filtered`.

The network (`transport`) and the detector are injected: tests never touch the network or torch."""
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import library as L
from .util import now_iso

HF = "https://datasets-server.huggingface.co"
DATASET = "madebyollin/megalith-10m"
SPLIT = "megalith"
SOURCE = "megalith-10m"
DEFAULT_ROWS = 9_580_688             # /info at the time of writing; used if /info fails
USER_AGENT = "yolo-cam-trainer/1.0"
MAX_BYTES = 15 * 1024 * 1024
PAGE = 20                            # rows per random offset
WORKERS = 4                          # polite: at most 4 downloads at a time
DET_BATCH = 16
PERSON_CONF = 0.35                   # a person at this confidence -> filtered
PERSON_LOW_CONF, PERSON_BIG = 0.15, 0.05   # a less certain person covering >= 5% of the photo -> filtered too
LABEL_CONF = 0.3                     # COCO labels recorded per photo


class TransportError(Exception):
    pass


class TooLarge(Exception):
    pass


class Resp:
    def __init__(self, status, body=b"", url="", ctype=""):
        self.status, self.body, self.url, self.ctype = status, body, url, ctype


class HttpTransport:
    """urllib GET with a generic User-Agent, a timeout and a byte cap. -> Resp; raises TransportError / TooLarge."""

    def __init__(self, timeout=20.0, user_agent=USER_AGENT):
        self.timeout, self.ua = timeout, user_agent

    def get(self, url, max_bytes=MAX_BYTES):
        req = urllib.request.Request(url, headers={"User-Agent": self.ua, "Accept": "*/*"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                n = r.headers.get("Content-Length")
                if n and n.isdigit() and int(n) > max_bytes:
                    raise TooLarge(f"{n} bytes")
                body = r.read(max_bytes + 1)
                if len(body) > max_bytes:
                    raise TooLarge(f"> {max_bytes} bytes")
                return Resp(r.status, body, r.geturl(), r.headers.get("Content-Type") or "")
        except urllib.error.HTTPError as e:
            return Resp(e.code, b"", url, "")
        except (urllib.error.URLError, OSError, ValueError) as e:      # timeouts are OSErrors
            raise TransportError(f"{type(e).__name__}: {e}"[:200])


def _get_retry(transport, url, max_bytes, tries=2, pause=1.0):
    """GET with limited retries on network errors / 429 / 5xx (not on other 4xx)."""
    last = None
    for i in range(tries):
        try:
            r = transport.get(url, max_bytes)
        except TransportError as e:
            last = e
        else:
            if r.status == 200 or (r.status < 500 and r.status != 429):
                return r
            last = TransportError(f"HTTP {r.status}")
        if i + 1 < tries:
            time.sleep(pause * (i + 1))
    raise last


class Megalith:
    def __init__(self, transport, pause=1.0):
        self.t, self.pause = transport, pause

    def total(self) -> int:
        try:
            r = _get_retry(self.t, f"{HF}/info?dataset={urllib.parse.quote(DATASET, safe='')}", 1 << 20, 2, self.pause)
            import json
            n = json.loads(r.body)["dataset_info"]["default"]["splits"][SPLIT]["num_examples"]
            return int(n) if int(n) > 0 else DEFAULT_ROWS
        except Exception:  # noqa: BLE001 - any problem: the known size is good enough for random offsets
            return DEFAULT_ROWS

    def rows(self, offset, length=PAGE):
        import json
        url = f"{HF}/rows?dataset={urllib.parse.quote(DATASET, safe='')}&config=default&split={SPLIT}&offset={int(offset)}&length={int(length)}"
        r = _get_retry(self.t, url, 4 << 20, 3, self.pause)
        if r.status != 200:
            raise TransportError(f"rows: HTTP {r.status}")
        try:
            rows = json.loads(r.body)["rows"]
        except (ValueError, KeyError, TypeError) as e:
            raise TransportError(f"rows: bad response ({e})")
        return [x.get("row") or {} for x in rows if isinstance(x, dict)]


def flickr_url(u) -> bool:
    try:
        p = urllib.parse.urlsplit(str(u))
    except ValueError:
        return False
    host = (p.hostname or "").lower()
    return p.scheme == "https" and (host == "staticflickr.com" or host.endswith(".staticflickr.com"))


def decode_photo(r: Resp):
    """-> (BGR image, None) or (None, skip reason). JPEG/PNG only; a redirect away from Flickr (photo deleted: Flickr
    then serves a 'photo unavailable' placeholder) is refused."""
    if r.status != 200:
        return None, f"HTTP {r.status}"
    if r.url and not flickr_url(r.url):
        return None, "unavailable (redirected)"
    b = r.body or b""
    if not (b[:3] == b"\xff\xd8\xff" or b[:8] == b"\x89PNG\r\n\x1a\n"):
        return None, "not a JPEG/PNG"
    img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.ndim != 3 or img.shape[0] < 8 or img.shape[1] < 8:
        return None, "cannot decode"
    return img, None


def person_verdict(dets):
    """dets: [(label, conf, box area fraction)] -> (has_person, max person conf, COCO labels)."""
    pc, person = 0.0, False
    for lab, conf, area in dets:
        if lab == "person":
            pc = max(pc, float(conf))
            if conf >= PERSON_CONF or (conf >= PERSON_LOW_CONF and area >= PERSON_BIG):
                person = True
    labels = sorted({lab for lab, conf, _ in dets if conf >= LABEL_CONF})
    return person, round(pc, 3), labels


def yolo_coco_detector(weights):
    """COCO-pretrained YOLO (the yolo26n-seg.pt baked into the trainer image) -> detect(list of BGR images) ->
    [[(label, conf, area fraction)], ...]. Imports ultralytics: only ever called inside the worker process."""
    from ultralytics import YOLO
    model = YOLO(str(weights))

    def detect(imgs):
        out = []
        for r in model.predict(list(imgs), conf=PERSON_LOW_CONF, imgsz=640, device="cpu", verbose=False, max_det=50):
            b, names = r.boxes, r.names
            if b is None or not len(b):
                out.append([])
                continue
            cls = b.cls.cpu().numpy().astype(int).tolist()
            conf = b.conf.cpu().numpy().tolist()
            wh = b.xywhn.cpu().numpy()[:, 2:4]
            out.append([(str(names[c]), float(s), float(w * h)) for c, s, (w, h) in zip(cls, conf, wh)])
        return out
    return detect


def prepare(row, resp):
    """Downloaded row -> (item for Library.add without coco/person, None) or (None, skip reason)."""
    img, why = decode_photo(resp)
    if why:
        return None, why
    h, w = img.shape[:2]
    why = L.shape_reason(w, h)
    if why:
        return None, why
    img = L.downscale(img)
    photo = L.encode_jpeg(img)
    thumb = L.encode_jpeg(L.downscale(img, L.THUMB_SIDE), 80)
    rec = {"id": row["_id"], "state": "pending", "reason": None, "note": None, "added": now_iso(), "reviewed": None,
           "source": SOURCE, "url": row["_url"], "page": row.get("url_source"), "licence": L.LICENCE,
           "w": int(img.shape[1]), "h": int(img.shape[0]), "bytes": len(photo), "hash": f"{L.ahash(img):016x}",
           "coco": [], "person": None, "checked": False}
    gr = L.graphic_reason(img)
    if gr:
        rec.update(state="filtered", reason=gr)
    return {"record": rec, "photo": photo, "thumb": thumb, "img": img}, None


def run_fetch(lib, count, transport, detector=None, detector_error=None, progress=lambda added, total, phase: None,
              rng=None, page=PAGE, workers=WORKERS, budget=4, pause=1.0):
    """Add up to `count` new pending photos. Stops when that many were added or after count*budget+40 candidates.
    -> stats dict (the job result)."""
    rng = rng or random.Random()
    src = Megalith(transport, pause)
    lib.ensure()
    lib.cleanup_orphans()
    known, hashes = lib.known_ids(), lib.hashes()
    total_rows = src.total()
    st = {"requested": count, "added": 0, "filtered": 0, "skipped": 0, "skip_reasons": {}, "candidates": 0,
          "download_errors": 0, "unchecked": 0, "person_check": "ok" if detector else f"unavailable: {detector_error or 'no detector'}"}
    max_cand = count * budget + 40
    row_fail = empty = 0

    def skip(reason, pid=None, seen=None):
        st["skipped"] += 1
        key = reason.split(" (")[0]
        st["skip_reasons"][key] = st["skip_reasons"].get(key, 0) + 1
        if pid and seen is not None:
            seen.append(pid)

    def phase():
        return f"fetching photos: {st['added']} of {count} added ({st['filtered']} filtered, {st['skipped']} skipped)"

    progress(0, count, "looking for photos")
    with ThreadPoolExecutor(max_workers=max(1, min(workers, WORKERS))) as pool:
        while st["added"] < count and st["candidates"] < max_cand:
            try:
                rows = src.rows(rng.randrange(0, max(1, total_rows - page + 1)), page)
                row_fail = 0
            except TransportError as e:
                row_fail += 1
                if row_fail >= 5:
                    raise TransportError(f"photo list not reachable ({e})")
                time.sleep(pause * row_fail)
                continue
            cands = []
            for row in rows:
                u = row.get("url_highres") if flickr_url(row.get("url_highres")) else row.get("url")
                if not flickr_url(u):
                    continue
                pid = L.photo_id(str(row.get("url_source") or u))
                if pid in known:
                    continue
                known.add(pid)
                cands.append(dict(row, _id=pid, _url=u))
            if not cands:
                empty += 1
                if empty >= 30:                                 # nothing new left where we look (tiny source / all seen)
                    break
                continue
            empty = 0
            cands = cands[:max(1, max_cand - st["candidates"])]
            st["candidates"] += len(cands)

            def dl(row):
                try:
                    r = _get_retry(transport, row["_url"], MAX_BYTES, 2, pause)
                    if r.status != 200 and row["_url"] != row.get("url") and flickr_url(row.get("url")):
                        r = _get_retry(transport, row["url"], MAX_BYTES, 2, pause)       # 500 px fallback
                    return r, None
                except TooLarge as e:
                    return None, f"too large ({e})"
                except TransportError as e:
                    return None, f"download failed ({e})"
            ready, seen = [], []
            for row, (resp, err) in zip(cands, pool.map(dl, cands)):
                if err:
                    if err.startswith("download failed"):
                        st["download_errors"] += 1
                        skip(err)                               # transient: may be tried again another time
                    else:
                        skip(err, row["_id"], seen)
                    continue
                item, why = prepare(row, resp)
                if why:
                    skip(why, row["_id"], seen)
                    continue
                h = int(item["record"]["hash"], 16)
                if L.near_duplicate(h, hashes):
                    skip("duplicate", row["_id"], seen)
                    continue
                hashes.append(h)
                ready.append(item)
            # people + COCO labels (batched; any failure: photos stay pending with a note, never approved)
            for i in range(0, len(ready), DET_BATCH):
                chunk = ready[i:i + DET_BATCH]
                dets, err = None, detector_error or "no detector"
                if detector is not None:
                    try:
                        dets = detector([it["img"] for it in chunk])
                        if len(dets) != len(chunk):
                            raise ValueError("detector returned a wrong number of results")
                    except Exception as e:  # noqa: BLE001
                        dets, err = None, f"{type(e).__name__}: {e}"[:160]
                        st["person_check"] = f"failed: {err}"
                for k, it in enumerate(chunk):
                    rec = it["record"]
                    if dets is None:
                        rec["note"] = f"not checked for people ({err})"
                        continue
                    person, pc, labels = person_verdict(dets[k])
                    rec.update(checked=True, coco=labels, person=pc)
                    if person:
                        rec.update(state="filtered", reason=f"person (confidence {pc:.2f})")
            commit = []
            for it in ready:
                rec = it["record"]
                if rec["state"] == "pending":
                    if st["added"] >= count:
                        known.discard(rec["id"])                # not stored, not seen: may come again later
                        continue
                    st["added"] += 1
                    st["unchecked"] += not rec["checked"]
                else:
                    st["filtered"] += 1
                commit.append({k: v for k, v in it.items() if k != "img"})
            if commit or seen:
                lib.add(commit, seen)
            progress(st["added"], count, phase())
    st["library"] = lib.counts()
    return st
