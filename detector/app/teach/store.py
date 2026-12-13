"""Teaching data of this detector under <teach>/objects (light: numpy+cv2 only). Ported from the trainer's store.

objects/<oid>/object.json
objects/<oid>/sessions/<sid>/{session.json, raw/, selected/, thumbs/, labels/, seeds.json, selection.json}
Everything of an object is deleted after the company confirmed receipt of its submission (app.teach.submit)."""
import os
import re
import shutil
import struct
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

from .util import now_iso, read_json, write_json_atomic

ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
FID_RE = re.compile(r"^\d{1,8}$")
MAX_OBJECTS = 5
MAX_FRAMES = 400
MAX_FRAME_BYTES = 5 * 1024 * 1024
MAX_DIM = 4096
MIN_DIM = 64
MIN_FINISH_FRAMES = 30
ROLES = ("train", "val")


class StoreError(Exception):
    def __init__(self, code, msg, **extra):
        super().__init__(msg)
        self.code, self.msg, self.extra = code, msg, extra


def valid_name(name) -> str:
    if not isinstance(name, str):
        raise StoreError(422, "name must be text")
    if any(c.isspace() and c != " " for c in name):
        raise StoreError(422, "name must not contain tabs or line breaks")
    n = " ".join(name.split())
    if not (1 <= len(n) <= 40) or not all(c.isalnum() or c in " -_." for c in n):
        raise StoreError(422, "name: 1-40 characters, letters/digits/space/-/_/. only")
    return n


def ascii_slug(s: str) -> str:
    out = re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")
    return out[:24] or "obj"


def check_id(x, what="id"):
    if not isinstance(x, str) or not ID_RE.match(x) or x in (".", ".."):
        raise StoreError(404, f"{what} not found")
    return x


def check_fid(x):
    if not isinstance(x, str) or not FID_RE.match(x):
        raise StoreError(404, "frame not found")
    return x


def jpeg_info(data: bytes):
    """Validate JPEG magic/size/dimensions/decodability. Returns (w, h). Raises StoreError(422/413)."""
    if len(data) > MAX_FRAME_BYTES:
        raise StoreError(413, f"frame larger than {MAX_FRAME_BYTES // 1048576} MB")
    if len(data) < 128 or data[:3] != b"\xff\xd8\xff":
        raise StoreError(422, "not a JPEG (bad magic bytes)")
    i, n, w, h = 2, len(data), None, None
    while i + 4 <= n:
        if data[i] != 0xFF:
            i += 1
            continue
        mk = data[i + 1]
        if mk == 0xFF:
            i += 1
            continue
        if mk in (0xD8, 0x01) or 0xD0 <= mk <= 0xD7:
            i += 2
            continue
        ln = struct.unpack(">H", data[i + 2:i + 4])[0]
        if mk in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if i + 9 <= n:
                h, w = struct.unpack(">HH", data[i + 5:i + 9])
            break
        if mk == 0xDA:
            break
        i += 2 + ln
    if not w or not h:
        raise StoreError(422, "JPEG header has no dimensions")
    if w > MAX_DIM or h > MAX_DIM:
        raise StoreError(422, f"frame larger than {MAX_DIM}px")
    if w < MIN_DIM or h < MIN_DIM:
        raise StoreError(422, f"frame smaller than {MIN_DIM}px")
    if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_REDUCED_COLOR_8) is None:
        raise StoreError(422, "JPEG cannot be decoded")
    return int(w), int(h)


def dir_bytes(p: Path) -> int:
    tot = 0
    for root, _, files in os.walk(p):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot


class Store:
    def __init__(self, cfg):
        self.cfg = cfg
        self.root = cfg.objects
        self.lock = threading.RLock()
        self.root.mkdir(parents=True, exist_ok=True)

    # ---- paths ----
    def odir(self, oid):
        d = self.root / check_id(oid, "object")
        if not d.is_dir():
            raise StoreError(404, "object not found")
        return d

    def sdir(self, oid, sid):
        d = self.odir(oid) / "sessions" / check_id(sid, "session")
        if not d.is_dir():
            raise StoreError(404, "session not found")
        return d

    # ---- objects ----
    def list_objects(self):
        out = []
        for d in sorted(self.root.iterdir()) if self.root.exists() else []:
            o = read_json(d / "object.json")
            if o:
                out.append(self.object_detail(o["id"]))
        out.sort(key=lambda o: o["created"])
        return out

    def object_detail(self, oid):
        d = self.odir(oid)
        o = read_json(d / "object.json")
        sess = []
        sd = d / "sessions"
        for s in sorted(sd.iterdir()) if sd.exists() else []:
            if s.is_dir():
                sess.append(self.session_status(oid, s.name))
        return {**o, "sessions": sess}

    def create_object(self, name):
        name = valid_name(name)
        with self.lock:
            objs = [read_json(d / "object.json") for d in self.root.iterdir() if (d / "object.json").exists()]
            if len(objs) >= MAX_OBJECTS:
                raise StoreError(409, f"at most {MAX_OBJECTS} objects")
            if any(o["name"].lower() == name.lower() for o in objs):
                raise StoreError(409, "an object with this name exists")
            oid = f"{ascii_slug(name)}-{uuid.uuid4().hex[:4]}"
            o = {"id": oid, "name": name, "class_name": name, "created": now_iso()}
            write_json_atomic(self.root / oid / "object.json", o)
            (self.root / oid / "sessions").mkdir(exist_ok=True)
        return {**o, "sessions": []}

    def rename_object(self, oid, name):
        name = valid_name(name)
        with self.lock:
            d = self.odir(oid)
            for x in self.root.iterdir():
                o = read_json(x / "object.json")
                if o and o["id"] != oid and o["name"].lower() == name.lower():
                    raise StoreError(409, "an object with this name exists")
            o = read_json(d / "object.json")
            o["name"] = o["class_name"] = name
            write_json_atomic(d / "object.json", o)
        return self.object_detail(oid)

    def delete_object(self, oid):
        with self.lock:
            shutil.rmtree(self.odir(oid))

    # ---- sessions ----
    def create_session(self, oid, role):
        if role not in ROLES:
            raise StoreError(422, "role must be train or val")
        with self.lock:
            d = self.odir(oid) / "sessions"
            for s in d.iterdir():
                j = read_json(s / "session.json")
                if j and j["role"] == role:
                    raise StoreError(409, f"this object already has a {role} session (delete it first)", session_id=j["id"])
            sid = f"{role}-{uuid.uuid4().hex[:4]}"
            j = {"id": sid, "role": role, "state": "recording", "started": now_iso(), "frames": 0, "fps_hint": 5, "notes": ""}
            for sub in ("raw",):
                (d / sid / sub).mkdir(parents=True)
            write_json_atomic(d / sid / "session.json", j)
            write_json_atomic(d / sid / "raw" / "index.json", [])
        return {"id": sid, "role": role, "state": "recording"}

    def session(self, oid, sid):
        return read_json(self.sdir(oid, sid) / "session.json")

    def delete_session(self, oid, sid):
        with self.lock:
            shutil.rmtree(self.sdir(oid, sid))

    def session_status(self, oid, sid):
        d = self.sdir(oid, sid)
        j = read_json(d / "session.json") or {}
        raw = read_json(d / "raw" / "index.json", [])
        sel = read_json(d / "selected" / "index.json", [])
        labs = self.labels(oid, sid) if (d / "labels").is_dir() else []
        st = {k: sum(1 for l in labs if l["status"] == k) for k in ("auto", "accepted", "rejected")}
        return {"id": sid, "role": j.get("role"), "state": j.get("state"), "started": j.get("started"),
                "frames": len(raw), "selected": len(sel), "labelled": len(labs), **st,
                "has_seed": (d / "seeds.json").exists(), "selection": read_json(d / "selection.json", {}).get("counts")}

    # ---- frames ----
    def add_frames(self, oid, sid, items):
        """items: [(jpeg_bytes, t_ms)] -> list of fids. Atomic per batch (all validated first)."""
        d = self.sdir(oid, sid)
        checked = [(b, t, jpeg_info(b)) for b, t in items]
        with self.lock:
            j = read_json(d / "session.json")
            if j["state"] != "recording":
                raise StoreError(409, "session is finished; no more frames")
            idx = read_json(d / "raw" / "index.json", [])
            if len(idx) + len(checked) > MAX_FRAMES:
                raise StoreError(409, f"at most {MAX_FRAMES} frames per session")
            nxt = (int(idx[-1]["fid"]) + 1) if idx else 0
            fids = []
            for b, t, (w, h) in checked:
                fid = f"{nxt:06d}"
                nxt += 1
                tmp = d / "raw" / f".{fid}.tmp"
                tmp.write_bytes(b)
                os.replace(tmp, d / "raw" / f"{fid}.jpg")
                idx.append({"fid": fid, "t_client_ms": t, "w": w, "h": h})
                fids.append(fid)
            write_json_atomic(d / "raw" / "index.json", idx)
            j["frames"] = len(idx)
            write_json_atomic(d / "session.json", j)
        return fids, len(idx)

    def finish(self, oid, sid):
        d = self.sdir(oid, sid)
        with self.lock:
            j = read_json(d / "session.json")
            n = len(read_json(d / "raw" / "index.json", []))
            if n < MIN_FINISH_FRAMES:
                raise StoreError(422, f"need at least {MIN_FINISH_FRAMES} frames, have {n}")
            j.update(state="finished", frames=n)
            write_json_atomic(d / "session.json", j)
        return j

    def frames(self, oid, sid, which="raw"):
        d = self.sdir(oid, sid)
        if which not in ("raw", "selected"):
            raise StoreError(422, "set must be raw or selected")
        idx = read_json(d / which / "index.json", [])
        labs = {l["fid"]: l for l in self.labels(oid, sid)} if which == "selected" else {}
        out = []
        for r in idx:
            l = labs.get(r["fid"])
            out.append({"fid": r["fid"], "t": r.get("t_client_ms"), "sharpness": r.get("sharpness"),
                        "status": l["status"] if l else None, "flags": l["flags"] if l else []})
        return out

    def frame_path(self, oid, sid, fid, kind="selected"):
        d = self.sdir(oid, sid)
        check_fid(fid)
        sub = {"raw": "raw", "selected": "selected", "thumb": "thumbs"}[kind]
        p = d / sub / f"{fid}.jpg"
        if not p.is_file() and kind == "selected":
            p = d / "raw" / f"{fid}.jpg"
        if not p.is_file():
            raise StoreError(404, "frame not found")
        return p

    def clear_derived(self, oid, sid):
        d = self.sdir(oid, sid)
        for sub in ("selected", "thumbs", "labels"):
            shutil.rmtree(d / sub, ignore_errors=True)
        for f in ("seeds.json", "selection.json"):
            (d / f).unlink(missing_ok=True)

    # ---- seeds / labels ----
    def seeds(self, oid, sid):
        return read_json(self.sdir(oid, sid) / "seeds.json", {"primary": None, "extra": []})

    def save_seed(self, oid, sid, seed, extra=False):
        d = self.sdir(oid, sid)
        with self.lock:
            s = read_json(d / "seeds.json", {"primary": None, "extra": []})
            if extra:
                s["extra"] = [e for e in s["extra"] if e["frame_id"] != seed["frame_id"]] + [seed]
            else:
                s["primary"] = seed
            write_json_atomic(d / "seeds.json", s)
        return s

    def label(self, oid, sid, fid):
        check_fid(fid)
        l = read_json(self.sdir(oid, sid) / "labels" / f"{fid}.json")
        if l is None:
            raise StoreError(404, "label not found")
        return l

    def write_label(self, oid, sid, l):
        write_json_atomic(self.sdir(oid, sid) / "labels" / f"{l['fid']}.json", l)

    def labels(self, oid, sid, with_polygons=True):
        d = self.sdir(oid, sid) / "labels"
        out = []
        for f in sorted(d.glob("*.json")) if d.is_dir() else []:
            l = read_json(f)
            if l:
                out.append(l)
        return out

    def set_status(self, oid, sid, fids, status):
        if status not in ("accepted", "rejected", "auto"):
            raise StoreError(422, "status must be accepted or rejected")
        with self.lock:
            n = 0
            for fid in fids:
                l = self.label(oid, sid, fid)
                l["status"], l["manual"] = status, True
                self.write_label(oid, sid, l)
                n += 1
        return n

    # ---- usage ----
    def usage(self):
        out = []
        for d in sorted(self.root.iterdir()) if self.root.exists() else []:
            o = read_json(d / "object.json")
            if o:
                out.append({"id": o["id"], "name": o["name"], "bytes": dir_bytes(d)})
        return out
