"""Import of objects that customers taught in their detector ("Teach a new object" -> Send).

Flow: detector --(client key, POST /api/updates/submissions)--> update server <--(publisher key)-- trainer (this module).
The trainer polls GET /api/updates/submissions every SUBMISSIONS_POLL_S (default 60 s; plus the "Check for new objects"
button), downloads each new submission (streamed, size-capped, sha256 checked against the listing and the response
header), validates it (same rules as the update server), converts it into the store layout that dsbuild.py consumes and
records it in /data/imports.json. Only then it DELETES the submission on the update server (decision: the update server
is a mailbox, not an archive). A submission id already in imports.json is never imported twice: it is only deleted
remotely. Invalid submissions are skipped (reported in last_error) and left on the server for a human to look at.

Submission zip (schema_version 1): submission.json + <role>/frames/<fid>.jpg + <role>/labels/<fid>.json, role train|val.
"""
import hashlib
import json
import math
import os
import re
import shutil
import threading
import uuid
import zipfile
from pathlib import Path

import cv2
import httpx
import numpy as np

from . import publish
from .store import MAX_FRAMES, MAX_FRAME_BYTES, StoreError, ascii_slug, jpeg_info, valid_name
from .util import now_iso, read_json, write_json_atomic

SCHEMA_VERSION = 1
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
CUSTOMER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,39}$")
MEMBER_RE = re.compile(r"^(train|val)/(frames|labels)/(\d{1,8})\.(jpg|json)$")
ROLES = ("train", "val")
MAX_LABEL_BYTES = 256 * 1024
MAX_META_BYTES = 1024 * 1024
MAX_POLY = 400
MAX_FLAGS = 20
LABEL_KEYS = ("fid", "polygon", "bbox", "area", "status", "flags", "w", "h", "seed", "score", "edited", "manual")
THUMB_PX = 160
RECENT = 20


class SubmissionError(Exception):
    pass


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _int(v, lo, hi):
    return isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi


def check_label(lab, fid, w, h):
    """Shape check of one label json (raises SubmissionError). Returns the label reduced to the known keys."""
    if not isinstance(lab, dict):
        raise SubmissionError(f"label {fid}: not a JSON object")
    if lab.get("fid") != fid:
        raise SubmissionError(f"label {fid}: fid does not match the file name")
    if lab.get("w") != w or lab.get("h") != h:
        raise SubmissionError(f"label {fid}: w/h do not match submission.json")
    poly = lab.get("polygon")
    if not isinstance(poly, list) or not 3 <= len(poly) <= MAX_POLY:
        raise SubmissionError(f"label {fid}: polygon needs 3..{MAX_POLY} points")
    for p in poly:
        if not (isinstance(p, list) and len(p) == 2 and _num(p[0]) and _num(p[1]) and -1 <= p[0] <= w + 1 and -1 <= p[1] <= h + 1):
            raise SubmissionError(f"label {fid}: bad polygon point")
    bb = lab.get("bbox")
    if not (isinstance(bb, list) and len(bb) == 4 and all(_num(x) for x in bb)):
        raise SubmissionError(f"label {fid}: bbox must be 4 numbers")
    if not _num(lab.get("area")) or lab["area"] < 0:
        raise SubmissionError(f"label {fid}: bad area")
    if lab.get("status") not in ("auto", "accepted"):
        raise SubmissionError(f"label {fid}: status must be auto or accepted")
    fl = lab.get("flags", [])
    if not isinstance(fl, list) or len(fl) > MAX_FLAGS or not all(isinstance(f, str) and 0 < len(f) <= 40 for f in fl):
        raise SubmissionError(f"label {fid}: bad flags")
    if lab["status"] == "auto" and "too_large" in fl:
        raise SubmissionError(f"label {fid}: auto label flagged too_large is not used for training and must not be sent")
    if lab.get("score") is not None and not _num(lab["score"]):
        raise SubmissionError(f"label {fid}: bad score")
    for k in ("seed", "edited", "manual"):
        if k in lab and not isinstance(lab[k], bool):
            raise SubmissionError(f"label {fid}: {k} must be true/false")
    return {k: lab[k] for k in LABEL_KEYS if k in lab}


def validate_submission(path):
    """Full structural check of a submission zip. Returns (meta, {role: [(fid, w, h, label)]}). Raises SubmissionError.
    Frames are checked for JPEG magic + header + decodability (store.jpeg_info)."""
    try:
        z = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as e:
        raise SubmissionError(f"not a valid zip file ({e})")
    with z:
        infos = z.infolist()
        names = [i.filename for i in infos]
        if len(set(names)) != len(names):
            raise SubmissionError("duplicate members in the zip")
        if len(infos) > 2 * 2 * MAX_FRAMES + 1:
            raise SubmissionError("too many members in the zip")
        members = {}
        for i in infos:
            if i.flag_bits & 0x1:
                raise SubmissionError("encrypted members are not allowed")
            n = i.filename
            if n == "submission.json":
                if i.file_size > MAX_META_BYTES:
                    raise SubmissionError("submission.json is too large")
                continue
            m = MEMBER_RE.match(n)
            if not m or i.is_dir():
                raise SubmissionError(f"unexpected member {n!r}")
            role, kind, fid, ext = m.groups()
            if (kind == "frames") != (ext == "jpg"):
                raise SubmissionError(f"unexpected member {n!r}")
            if i.file_size > (MAX_FRAME_BYTES if ext == "jpg" else MAX_LABEL_BYTES):
                raise SubmissionError(f"member {n!r} is too large")
            members.setdefault(role, {}).setdefault(fid, {})[kind] = n
        if "submission.json" not in names:
            raise SubmissionError("submission.json is missing")
        try:
            meta = json.loads(z.read("submission.json"))
        except (ValueError, UnicodeDecodeError):
            raise SubmissionError("submission.json is not valid JSON")
        if not isinstance(meta, dict) or meta.get("schema_version") != SCHEMA_VERSION:
            raise SubmissionError(f"submission.json: schema_version must be {SCHEMA_VERSION}")
        if not isinstance(meta.get("submission_id"), str) or not UUID_RE.match(meta["submission_id"]):
            raise SubmissionError("submission.json: submission_id must be a lowercase uuid")
        obj = meta.get("object")
        if not isinstance(obj, dict):
            raise SubmissionError("submission.json: object missing")
        try:
            name, cname = valid_name(obj.get("name")), valid_name(obj.get("class_name"))
        except StoreError as e:
            raise SubmissionError(f"submission.json: object {e.msg}")
        sessions = meta.get("sessions")
        if not isinstance(sessions, list) or not 1 <= len(sessions) <= 2:
            raise SubmissionError("submission.json: sessions must be a list of 1-2 entries")
        out = {}
        for s in sessions:
            if not isinstance(s, dict) or s.get("role") not in ROLES or s["role"] in out:
                raise SubmissionError("submission.json: each session needs a unique role train|val")
            fr = s.get("frames")
            if not isinstance(fr, list) or len(fr) > MAX_FRAMES:
                raise SubmissionError(f"submission.json: {s['role']} frames must be a list of at most {MAX_FRAMES}")
            rows, seen = [], set()
            for f in fr:
                if not isinstance(f, dict) or not isinstance(f.get("fid"), str) or not re.match(r"^\d{1,8}$", f["fid"]) or f["fid"] in seen:
                    raise SubmissionError(f"submission.json: bad frame entry in {s['role']}")
                if not _int(f.get("w"), 64, 4096) or not _int(f.get("h"), 64, 4096):
                    raise SubmissionError(f"submission.json: frame {f['fid']} needs w/h 64..4096")
                seen.add(f["fid"])
                rows.append((f["fid"], f["w"], f["h"]))
            have = members.get(s["role"], {})
            if set(have) != seen:
                raise SubmissionError(f"{s['role']}: frames in the zip do not match submission.json")
            for fid, kinds in have.items():
                if set(kinds) != {"frames", "labels"}:
                    raise SubmissionError(f"{s['role']}: frame {fid} needs both its jpg and its label")
            out[s["role"]] = rows
        if set(members) - set(out):
            raise SubmissionError("zip has frames of a session that submission.json does not list")
        if not out.get("train"):
            raise SubmissionError("the train session needs at least one frame")
        res = {}
        for role, rows in out.items():
            res[role] = []
            for fid, w, h in rows:
                data = z.read(f"{role}/frames/{fid}.jpg")
                try:
                    jw, jh = jpeg_info(data)
                except StoreError as e:
                    raise SubmissionError(f"{role}/frames/{fid}.jpg: {e.msg}")
                if (jw, jh) != (w, h):
                    raise SubmissionError(f"{role}/frames/{fid}.jpg: size {jw}x{jh} differs from submission.json")
                try:
                    lab = json.loads(z.read(f"{role}/labels/{fid}.json"))
                except (ValueError, UnicodeDecodeError):
                    raise SubmissionError(f"{role}/labels/{fid}.json is not valid JSON")
                res[role].append((fid, w, h, check_label(lab, fid, w, h)))
        meta = {**meta, "object": {"name": name, "class_name": cname}}
        return meta, res


def existing_names(cfg) -> set:
    """Lower-cased names already used by objects in the trainer (class_name and display name)."""
    out = set()
    for d in cfg.objects.iterdir() if cfg.objects.exists() else []:
        o = read_json(d / "object.json") if d.is_dir() and not d.name.startswith(".") else None
        if o:
            out.update(str(o.get(k) or "").lower() for k in ("class_name", "name") if o.get(k))
    return out


def unique_name(base: str, taken) -> str:
    """Owner's rule: "pen" is free -> "pen"; taken -> "pen2"; also taken -> "pen3"; ... (case-insensitive, max 40)."""
    taken = {t.lower() for t in taken}
    if base.lower() not in taken:
        return base
    n = 2
    while True:
        suffix = str(n)
        cand = base[:40 - len(suffix)].rstrip() + suffix
        if cand.lower() not in taken:
            return cand
        n += 1


def import_submission(cfg, path, customer, received=None):
    """Validate + convert a submission zip into objects/<oid>/ (staged in objects/.tmp-*, then renamed). Returns object.json.
    The object gets a name no other trainer object has (pen, pen2, pen3...); the name the customer typed is kept as
    taught_name. Callers serialise imports (Importer.lock), so two imports cannot pick the same name."""
    meta, sessions = validate_submission(path)
    taught = meta["object"]["class_name"] or meta["object"]["name"]
    taken = existing_names(cfg)
    name, cname = unique_name(meta["object"]["name"], taken), unique_name(taught, taken)
    cfg.objects.mkdir(parents=True, exist_ok=True)
    oid = f"{ascii_slug(meta['object']['name'])}-{uuid.uuid4().hex[:4]}"
    while (cfg.objects / oid).exists():
        oid = f"{ascii_slug(meta['object']['name'])}-{uuid.uuid4().hex[:4]}"
    stage = cfg.objects / f".tmp-{uuid.uuid4().hex[:10]}"
    stage.mkdir()
    try:
        with zipfile.ZipFile(path) as z:
            for role, rows in sessions.items():
                sid = f"{role}-{uuid.uuid4().hex[:4]}"
                sd = stage / "sessions" / sid
                for sub in ("selected", "labels", "thumbs"):
                    (sd / sub).mkdir(parents=True)
                idx = []
                for fid, w, h, lab in rows:
                    data = z.read(f"{role}/frames/{fid}.jpg")
                    (sd / "selected" / f"{fid}.jpg").write_bytes(data)
                    write_json_atomic(sd / "labels" / f"{fid}.json", lab)
                    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                    s = THUMB_PX / max(img.shape[:2])
                    th = cv2.resize(img, (max(1, round(img.shape[1] * s)), max(1, round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(sd / "thumbs" / f"{fid}.jpg"), th, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    idx.append({"fid": fid, "t_client_ms": None, "w": w, "h": h})
                write_json_atomic(sd / "selected" / "index.json", idx)
                write_json_atomic(sd / "session.json", {"id": sid, "role": role, "state": "finished", "started": meta.get("created"),
                                                        "frames": len(rows), "source": "submission"})
        o = {"id": oid, "name": name, "class_name": cname, "taught_name": taught, "customer": customer,
             "submission_id": meta["submission_id"], "created": str(meta.get("created") or "")[:40] or None,
             "received": received, "imported": now_iso(), "detector_version": str(meta.get("detector_version") or "")[:40] or None,
             "source": "submission"}
        write_json_atomic(stage / "object.json", o)
        os.rename(stage, cfg.objects / oid)
        stage = None
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)
    return o


class ImportFailed(Exception):
    def __init__(self, status, msg):
        super().__init__(msg)
        self.status, self.msg = status, msg


class Importer:
    """Polls the update server for customer submissions (thread) and imports them. check() is also the manual button."""

    def __init__(self, cfg, transport=None):
        self.cfg, self.transport = cfg, transport
        self.lock = threading.Lock()
        self.last_check = None
        self.last_error = None
        self.checking = False
        self._stop = threading.Event()
        self._thread = None

    @property
    def path(self) -> Path:
        return self.cfg.data / "imports.json"

    def imported(self) -> dict:
        d = read_json(self.path, {})
        return d if isinstance(d, dict) else {}

    def status(self) -> dict:
        st = publish.status(self.cfg)
        imp = self.imported()
        recent = sorted(({"submission_id": k, **v} for k, v in imp.items() if isinstance(v, dict)), key=lambda r: r.get("imported") or "", reverse=True)
        hint = st["hint"].replace("Publishing is off", "Fetching customer objects is off") if st["hint"] else None
        return {"enabled": st["enabled"], "hint": hint, "server": st["server"],
                "interval_s": self.cfg.submissions_poll_s if self.cfg.submissions_poll_s > 0 else None,
                "last_check": self.last_check, "last_error": self.last_error, "checking": self.checking,
                "imported_total": len(imp), "recent": recent[:RECENT]}

    # ---- background loop ----
    def start(self):
        if self._thread or not publish.enabled(self.cfg) or self.cfg.submissions_poll_s <= 0:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True, name="submissions")
        self._thread.start()

    def stop(self):
        self._stop.set()

    def _loop(self):
        if self._stop.wait(3.0):
            return
        while not self._stop.is_set():
            try:
                self.check()
            except ImportFailed:
                pass                       # kept in last_error
            except Exception as e:  # noqa: BLE001 - the loop must never die
                self.last_error = f"submission check failed: {e}"
            self._stop.wait(max(5.0, self.cfg.submissions_poll_s))

    # ---- HTTP ----
    def _client(self, timeout=None):
        return httpx.Client(base_url=self.cfg.update_url, transport=self.transport, follow_redirects=False,
                            timeout=httpx.Timeout(timeout or self.cfg.update_timeout_s, connect=5.0),
                            headers={"Authorization": f"Bearer {self.cfg.publish_key}", "User-Agent": "yolo-cam-trainer"})

    def _fail(self, r):
        try:
            msg = r.json().get("error")
        except Exception:  # noqa: BLE001
            msg = None
        if r.status_code == 401:
            return ImportFailed(502, "the update server refused the publisher key (UPDATE_PUBLISH_KEY does not match)")
        return ImportFailed(502, f"update server answered HTTP {r.status_code}" + (f": {msg}" if msg else ""))

    def check(self) -> dict:
        """List + import every new submission. Raises ImportFailed (503 not configured / 502 server problem)."""
        if not publish.enabled(self.cfg):
            raise ImportFailed(503, self.status()["hint"])
        with self.lock:
            self.checking = True
            try:
                return self._check()
            except httpx.HTTPError as e:
                self.last_error = f"update server unreachable at {self.cfg.update_url} ({type(e).__name__})"
                raise ImportFailed(502, self.last_error) from None
            except ImportFailed as e:
                self.last_error = e.msg
                raise
            finally:
                self.checking = False

    def _check(self) -> dict:
        with self._client() as c:
            r = c.get("/api/updates/submissions")
            if r.status_code != 200:
                raise self._fail(r)
            try:
                subs = r.json().get("submissions") or []
            except (ValueError, AttributeError):
                raise ImportFailed(502, "update server sent an invalid submission list")
            done, errors, imp = [], [], self.imported()
            for s in subs:
                if not isinstance(s, dict):
                    continue
                sid, cust = s.get("submission_id"), s.get("customer")
                if not isinstance(sid, str) or not UUID_RE.match(sid) or not isinstance(cust, str) or not CUSTOMER_RE.match(cust):
                    errors.append(f"skipped a malformed submission entry: {str(sid)[:60]}")
                    continue
                try:
                    if sid not in imp:
                        o = self._import_one(c, s, sid, cust)
                        imp[sid] = {"customer": cust, "object_id": o["id"], "name": o["name"], "imported": o["imported"]}
                        write_json_atomic(self.path, imp)
                        done.append({"submission_id": sid, "customer": cust, "object_id": o["id"], "name": o["name"]})
                    d = c.delete(f"/api/updates/submissions/{cust}/{sid}")
                    if d.status_code not in (200, 404):
                        errors.append(f"{cust}/{sid}: imported, but the update server did not delete it (HTTP {d.status_code})")
                except SubmissionError as e:
                    errors.append(f"{cust}/{sid}: invalid submission, not imported: {e}")
                except ImportFailed as e:
                    errors.append(f"{cust}/{sid}: {e.msg}")
        self.last_check = now_iso()
        self.last_error = "; ".join(errors)[:1000] if errors else None
        return {"imported": done, "errors": errors}

    def _import_one(self, c, s, sid, cust):
        cap = int(self.cfg.max_submission_mb) << 20
        listed = s.get("bytes")
        if isinstance(listed, int) and listed > 0:
            if listed > cap:
                raise ImportFailed(413, f"submission is larger than {self.cfg.max_submission_mb} MB - not imported")
            cap = listed
        want = str(s.get("sha256") or "").lower()
        if not re.match(r"^[0-9a-f]{64}$", want):
            raise ImportFailed(502, "the listing has no valid sha256")
        inc = self.cfg.data / ".incoming"
        inc.mkdir(parents=True, exist_ok=True)
        tmp = inc / f"{sid}.zip"
        try:
            h, total = hashlib.sha256(), 0
            with c.stream("GET", f"/api/updates/submissions/{cust}/{sid}/package") as r:
                if r.status_code != 200:
                    r.read()
                    raise self._fail(r)
                hdr = (r.headers.get("x-submission-sha256") or "").lower()
                with open(tmp, "wb") as f:
                    for b in r.iter_bytes(1 << 20):
                        total += len(b)
                        if total > cap:
                            raise ImportFailed(502, "download is larger than announced - refused")
                        h.update(b)
                        f.write(b)
            got = h.hexdigest()
            if got != want or (hdr and hdr != want):
                raise ImportFailed(502, "downloaded submission does not match its checksum - not imported")
            return import_submission(self.cfg, tmp, cust, s.get("received"))
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass
