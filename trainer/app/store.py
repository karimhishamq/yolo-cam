"""Objects received from customers (read side) under /data/objects (light: numpy+cv2 only).

objects/<oid>/object.json                       {id, name, class_name, customer, submission_id, created, received, ...}
objects/<oid>/sessions/<sid>/{session.json, selected/, thumbs/, labels/}
Objects are written only by app.submissions (import of a customer submission); dsbuild.py reads this layout.
Recording / selection / SAM labelling moved to the detector ("Teach a new object").
"""
import os
import re
import shutil
import struct
import threading
from pathlib import Path

import cv2
import numpy as np

from .util import read_json

ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
FID_RE = re.compile(r"^\d{1,8}$")
MAX_FRAMES = 400                 # per session (role) of a submission
MAX_FRAME_BYTES = 5 * 1024 * 1024
MAX_DIM = 4096
MIN_DIM = 64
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
            if d.name.startswith(".") or not d.is_dir():           # .tmp-* = an import being staged
                continue
            o = read_json(d / "object.json")
            if o:
                out.append(self.object_detail(o["id"]))
        out.sort(key=lambda o: o.get("received") or o.get("created") or "", reverse=True)
        return out

    def object_detail(self, oid):
        d = self.odir(oid)
        o = read_json(d / "object.json")
        sess = []
        sd = d / "sessions"
        for s in sorted(sd.iterdir()) if sd.exists() else []:
            if s.is_dir() and not s.name.startswith("."):
                sess.append(self.session_status(oid, s.name))
        sess.sort(key=lambda x: 0 if x["role"] == "train" else 1)
        return {**o, "sessions": sess, "samples": self.samples(oid, sess)}

    def samples(self, oid, sess, n=8):
        """Up to n eligible labels (same rule as dsbuild: accepted, or auto without too_large), train session first."""
        out = []
        for s in sess:
            for l in self.labels(oid, s["id"]):
                if len(out) >= n:
                    return out
                if len(l.get("polygon") or []) >= 3 and (l.get("status") == "accepted" or (l.get("status") == "auto" and "too_large" not in (l.get("flags") or []))):
                    out.append({"sid": s["id"], "fid": l["fid"]})
        return out

    def delete_object(self, oid):
        with self.lock:
            shutil.rmtree(self.odir(oid))

    # ---- sessions ----
    def session(self, oid, sid):
        return read_json(self.sdir(oid, sid) / "session.json")

    def session_status(self, oid, sid):
        d = self.sdir(oid, sid)
        j = read_json(d / "session.json") or {}
        raw = read_json(d / "raw" / "index.json", [])
        sel = read_json(d / "selected" / "index.json", [])
        labs = self.labels(oid, sid) if (d / "labels").is_dir() else []
        st = {k: sum(1 for l in labs if l["status"] == k) for k in ("auto", "accepted", "rejected")}
        return {"id": sid, "role": j.get("role"), "state": j.get("state"), "started": j.get("started"),
                "frames": len(raw) or int(j.get("frames") or 0), "selected": len(sel), "labelled": len(labs), **st}

    # ---- frames ----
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

    # ---- labels (read-only) ----
    def label(self, oid, sid, fid):
        check_fid(fid)
        l = read_json(self.sdir(oid, sid) / "labels" / f"{fid}.json")
        if l is None:
            raise StoreError(404, "label not found")
        return l

    def labels(self, oid, sid, with_polygons=True):
        d = self.sdir(oid, sid) / "labels"
        out = []
        for f in sorted(d.glob("*.json")) if d.is_dir() else []:
            l = read_json(f)
            if l:
                out.append(l)
        return out

    # ---- usage ----
    def usage(self):
        out = []
        for d in sorted(self.root.iterdir()) if self.root.exists() else []:
            o = read_json(d / "object.json") if not d.name.startswith(".") else None
            if o:
                out.append({"id": o["id"], "name": o["name"], "bytes": dir_bytes(d)})
        return out
