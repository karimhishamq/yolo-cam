"""Customer submissions (labelled teaching data sent by detectors) - structural validation + storage.

A submission is a zip (schema_version 1) built by a detector's "Teach a new object" -> Send:

  submission.json                    {schema_version, submission_id (uuid), object{name, class_name}, detector_version,
                                      created, sessions[{role, frames[{fid, w, h}]}], counts{train, val, frames}}
  <role>/frames/<fid>.jpg            role = train | val, fid = digits
  <role>/labels/<fid>.json           {fid, polygon, bbox, area, status auto|accepted, flags, w, h, seed?, score?, edited?, manual?}

Nothing else is allowed (zip-slip safe names, no directories, no extra members). Storage (own volume):

  submissions/<customer>/<submission_id>/submission.zip   exactly as uploaded
  submissions/<customer>/<submission_id>/meta.json        summary + sha256 + fetched/downloads

Staged in submissions/<customer>/.tmp-* and renamed into place; deleted via .del-* + rmtree.
"""
import json
import math
import os
import re
import shutil
import threading
import uuid
import zipfile
from pathlib import Path

from .store import CUSTOMER_RE, now_iso, read_json, write_json_atomic

SCHEMA_VERSION = 1
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
MEMBER_RE = re.compile(r"^(train|val)/(frames|labels)/(\d{1,8})\.(jpg|json)$")
ROLES = ("train", "val")
MAX_FRAMES_PER_ROLE = 400
MAX_JPEG = 5 * 2**20
MAX_LABEL = 256 * 2**10
MAX_SUBMISSION_JSON = 2**20
MAX_POLY = 400
MAX_FLAGS = 20


class SubmissionError(Exception):
    pass


def valid_name(n) -> bool:
    return isinstance(n, str) and 1 <= len(n) <= 40 and n == n.strip() and all(c.isalnum() or c in " -_." for c in n)


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _int_in(v, lo, hi) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and lo <= v <= hi


def _read(z, info, cap):
    if info.file_size > cap:
        raise SubmissionError(f"{info.filename}: too large")
    with z.open(info) as f:
        data = f.read(cap + 1)
    if len(data) > cap:
        raise SubmissionError(f"{info.filename}: too large")
    return data


def _check_label(lab, fid, w, h, name):
    if not isinstance(lab, dict):
        raise SubmissionError(f"{name}: must be a JSON object")
    if lab.get("fid") != fid:
        raise SubmissionError(f"{name}: fid does not match the file name")
    if lab.get("w") != w or lab.get("h") != h:
        raise SubmissionError(f"{name}: w/h do not match submission.json")
    poly = lab.get("polygon")
    if not isinstance(poly, list) or not 3 <= len(poly) <= MAX_POLY:
        raise SubmissionError(f"{name}: polygon needs 3..{MAX_POLY} points")
    for p in poly:
        if not (isinstance(p, list) and len(p) == 2 and _num(p[0]) and _num(p[1])
                and -1 <= p[0] <= w + 1 and -1 <= p[1] <= h + 1):
            raise SubmissionError(f"{name}: bad polygon point")
    bb = lab.get("bbox")
    if not (isinstance(bb, list) and len(bb) == 4 and all(_num(v) for v in bb)):
        raise SubmissionError(f"{name}: bad bbox")
    if not _num(lab.get("area")) or lab["area"] < 0:
        raise SubmissionError(f"{name}: bad area")
    st = lab.get("status")
    if st not in ("auto", "accepted"):
        raise SubmissionError(f"{name}: status must be auto or accepted")
    fl = lab.get("flags")
    if not isinstance(fl, list) or len(fl) > MAX_FLAGS or not all(isinstance(x, str) and len(x) <= 40 for x in fl):
        raise SubmissionError(f"{name}: bad flags")
    if st == "auto" and "too_large" in fl:
        raise SubmissionError(f"{name}: auto label flagged too_large is not usable")
    for k in ("seed", "edited", "manual"):
        if k in lab and not isinstance(lab[k], bool):
            raise SubmissionError(f"{name}: {k} must be true/false")
    if "score" in lab and lab["score"] is not None and not _num(lab["score"]):
        raise SubmissionError(f"{name}: bad score")


def validate_submission(path, max_total_bytes) -> dict:
    """Structural check of a submission zip. Returns the parsed submission.json. Raises SubmissionError."""
    try:
        z = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError, ValueError):
        raise SubmissionError("not a zip file") from None
    with z:
        infos = z.infolist()
        names, members, total = set(), {}, 0
        sub_info = None
        for i in infos:
            n = i.filename
            if n in names:
                raise SubmissionError(f"duplicate member {n!r}")
            names.add(n)
            if i.flag_bits & 0x1:
                raise SubmissionError(f"{n!r} is encrypted")
            if i.is_dir():
                raise SubmissionError(f"directory entries are not allowed ({n!r})")
            total += i.file_size
            if total > max_total_bytes:
                raise SubmissionError("submission is too large when unpacked")
            if n == "submission.json":
                sub_info = i
                continue
            m = MEMBER_RE.match(n)
            if not m or (m.group(2) == "frames") != (m.group(4) == "jpg"):
                raise SubmissionError(f"unexpected member {n!r}")
            members.setdefault(m.group(1), {}).setdefault(m.group(3), {})[m.group(2)] = i
        if sub_info is None:
            raise SubmissionError("submission.json is missing")
        try:
            sub = json.loads(_read(z, sub_info, MAX_SUBMISSION_JSON))
        except (ValueError, UnicodeDecodeError):
            raise SubmissionError("submission.json is not valid JSON") from None
        if not isinstance(sub, dict):
            raise SubmissionError("submission.json must be an object")
        if sub.get("schema_version") != SCHEMA_VERSION:
            raise SubmissionError(f"unsupported schema_version (expected {SCHEMA_VERSION})")
        if not isinstance(sub.get("submission_id"), str) or not UUID_RE.match(sub["submission_id"]):
            raise SubmissionError("submission_id must be a lowercase uuid")
        obj = sub.get("object")
        if not isinstance(obj, dict) or not valid_name(obj.get("name")) or not valid_name(obj.get("class_name")):
            raise SubmissionError("object.name / object.class_name: 1-40 letters, digits, space, '-', '_' or '.'")
        for k in ("detector_version", "created"):
            if not isinstance(sub.get(k), str) or len(sub[k]) > 40:
                raise SubmissionError(f"{k} must be a string of at most 40 characters")
        sess = sub.get("sessions")
        if not isinstance(sess, list) or not 1 <= len(sess) <= 2:
            raise SubmissionError("sessions must be a list of 1-2 sessions")
        frames_by_role = {}
        for s in sess:
            if not isinstance(s, dict) or s.get("role") not in ROLES or s["role"] in frames_by_role:
                raise SubmissionError("each session needs a unique role train|val")
            fr = s.get("frames")
            if not isinstance(fr, list) or len(fr) > MAX_FRAMES_PER_ROLE:
                raise SubmissionError(f"{s['role']}: frames must be a list of at most {MAX_FRAMES_PER_ROLE}")
            d = {}
            for f in fr:
                if not (isinstance(f, dict) and isinstance(f.get("fid"), str) and re.fullmatch(r"\d{1,8}", f["fid"])
                        and _int_in(f.get("w"), 64, 4096) and _int_in(f.get("h"), 64, 4096)) or f["fid"] in d:
                    raise SubmissionError(f"{s['role']}: bad frame entry")
                d[f["fid"]] = (f["w"], f["h"])
            frames_by_role[s["role"]] = d
        for role in set(members) | set(frames_by_role):
            want, have = set(frames_by_role.get(role, {})), set(members.get(role, {}))
            if want != have:
                raise SubmissionError(f"{role}: frames in submission.json do not match the zip members")
        if not frames_by_role.get("train"):
            raise SubmissionError("the train session needs at least one frame")
        counts = sub.get("counts")
        n_tr, n_va = len(frames_by_role.get("train", {})), len(frames_by_role.get("val", {}))
        if not isinstance(counts, dict) or counts.get("train") != n_tr or counts.get("val", 0) != n_va or counts.get("frames") != n_tr + n_va:
            raise SubmissionError("counts do not match the frames")
        for role, fids in members.items():
            for fid, parts in fids.items():
                if "frames" not in parts or "labels" not in parts:
                    raise SubmissionError(f"{role}/{fid}: frame and label must both be present")
                jpg = _read(z, parts["frames"], MAX_JPEG)
                if jpg[:3] != b"\xff\xd8\xff":
                    raise SubmissionError(f"{role}/frames/{fid}.jpg is not a JPEG")
                name = f"{role}/labels/{fid}.json"
                try:
                    lab = json.loads(_read(z, parts["labels"], MAX_LABEL))
                except (ValueError, UnicodeDecodeError):
                    raise SubmissionError(f"{name}: not valid JSON") from None
                w, h = frames_by_role[role][fid]
                _check_label(lab, fid, w, h, name)
        return sub


class SubmissionStore:
    def __init__(self, data):
        self.root = Path(data) / "submissions"
        self._lock = threading.Lock()

    @staticmethod
    def valid_ids(customer, sid) -> bool:
        return isinstance(customer, str) and bool(CUSTOMER_RE.match(customer)) and isinstance(sid, str) and bool(UUID_RE.match(sid))

    def _dir(self, customer, sid) -> Path:
        return self.root / customer / sid

    def find(self, sid):
        """(customer, meta) of an existing submission id, any customer; or (None, None)."""
        try:
            custs = [d for d in self.root.iterdir() if d.is_dir() and CUSTOMER_RE.match(d.name)]
        except OSError:
            return None, None
        for d in custs:
            if (d / sid / "submission.zip").is_file():
                return d.name, read_json(d / sid / "meta.json") or {}
        return None, None

    def get(self, customer, sid):
        if not self.valid_ids(customer, sid):
            return None
        d = self._dir(customer, sid)
        m = read_json(d / "meta.json")
        return m if isinstance(m, dict) and (d / "submission.zip").is_file() else None

    def zip_path(self, customer, sid) -> Path:
        return self._dir(customer, sid) / "submission.zip"

    def add(self, upload: Path, customer: str, sub: dict, sha256: str, nbytes: int):
        """Move a validated upload into place. Returns (meta, None) or (None, (existing_customer, existing_meta))."""
        sid = sub["submission_id"]
        with self._lock:
            cust, old = self.find(sid)
            if cust is not None:
                return None, (cust, old)
            cdir = self.root / customer
            cdir.mkdir(parents=True, exist_ok=True)
            meta = {"submission_id": sid, "customer": customer,
                    "object": {"name": sub["object"]["name"], "class_name": sub["object"]["class_name"]},
                    "counts": sub["counts"], "detector_version": sub["detector_version"], "created": sub["created"],
                    "received": now_iso(), "sha256": sha256, "bytes": nbytes, "fetched": None, "downloads": 0}
            stage = cdir / f".tmp-{uuid.uuid4().hex[:12]}"
            stage.mkdir()
            try:
                os.replace(upload, stage / "submission.zip")
                write_json_atomic(stage / "meta.json", meta)
                os.rename(stage, cdir / sid)
                stage = None
            finally:
                if stage is not None:
                    shutil.rmtree(stage, ignore_errors=True)
            return meta, None

    def list(self) -> list:
        out = []
        try:
            custs = sorted(d for d in self.root.iterdir() if d.is_dir() and CUSTOMER_RE.match(d.name))
        except OSError:
            return out
        for c in custs:
            for d in c.iterdir():
                if d.is_dir() and UUID_RE.match(d.name):
                    m = self.get(c.name, d.name)
                    if m:
                        out.append(m)
        out.sort(key=lambda m: (m.get("received") or "", m["submission_id"]))
        return out

    def count(self) -> int:
        return len(self.list())

    def mark_fetched(self, customer, sid):
        with self._lock:
            m = self.get(customer, sid)
            if m is None:
                return
            m["fetched"] = now_iso()
            m["downloads"] = int(m.get("downloads") or 0) + 1
            write_json_atomic(self._dir(customer, sid) / "meta.json", m)

    def delete(self, customer, sid) -> bool:
        with self._lock:
            if self.get(customer, sid) is None:
                return False
            trash = self.root / customer / f".del-{uuid.uuid4().hex[:8]}"
            os.rename(self._dir(customer, sid), trash)
            shutil.rmtree(trash, ignore_errors=True)
            return True
