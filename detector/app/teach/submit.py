"""Send a taught object to the company: submission package -> update server -> verify receipt -> delete local data.

The detector only makes an OUTGOING request: POST {UPDATE_SERVER_URL}/api/updates/submissions with
"Authorization: Bearer {UPDATE_CLIENT_KEY}" (the update server derives the customer from the key). Body = the submission
zip (streamed, Content-Type application/zip). The server answers {submission_id, sha256, bytes, received}; only when
submission_id and sha256 match what was built here is the object's local data (frames, labels, thumbs, jobs) deleted.
Any failure leaves everything in place for a retry.

Submission zip (schema_version 1; format documented in docs/architecture.md):
  submission.json                       {schema_version, submission_id, object{name, class_name}, detector_version, created,
                                         sessions[{role, frames[{fid, w, h}]}], counts{train, val, frames}}
  <role>/frames/<fid>.jpg               the SELECTED frames that have a usable label (role = train | val)
  <role>/labels/<fid>.json              {fid, polygon, bbox, area, status, flags, w, h, seed, score, edited?, manual?}
Usable = what the trainer's dataset builder uses: status "accepted", or "auto" without the "too_large" flag.
The zip is deterministic for a given (object state, submission id, created): a retry after a lost reply re-sends the same
bytes, and a 409 "already received" with the same sha256 counts as confirmed.

TODO(privacy): before Send, show the customer what leaves the machine (frames of their camera) and get consent; then record
the consent (who/when) in submission.json. Not designed yet - owner decision.
"""
import hashlib
import io
import json
import logging
import os
import re
import shutil
import uuid
import zipfile

import httpx

from .util import now_iso, read_json, write_json_atomic

log = logging.getLogger("detector")
SCHEMA_VERSION = 1
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
LABEL_KEYS = ("fid", "polygon", "bbox", "area", "status", "flags", "w", "h", "seed", "score", "edited", "manual")
ZDATE = (2020, 1, 1, 0, 0, 0)
MAX_SENT = 100


class SendError(Exception):
    def __init__(self, status, msg):
        super().__init__(msg)
        self.status, self.msg = status, msg


def usable(lab) -> bool:
    """Same rule as the trainer's dsbuild.eligible(): >= 3 points and accepted, or auto without too_large."""
    return bool(lab) and len(lab.get("polygon") or []) >= 3 and (
        lab.get("status") == "accepted" or (lab.get("status") == "auto" and "too_large" not in (lab.get("flags") or [])))


def collect(store, oid):
    """[(role, sdir, [(fid, label, w, h)])] of usable labelled selected frames, train first."""
    out = []
    for s in store.object_detail(oid)["sessions"]:
        if s["role"] not in ("train", "val"):
            continue
        sdir = store.sdir(oid, s["id"])
        sel = {r["fid"]: r for r in read_json(sdir / "selected" / "index.json", [])}
        items = []
        for lab in store.labels(oid, s["id"]):
            fid = lab.get("fid")
            if fid in sel and usable(lab) and (sdir / "selected" / f"{fid}.jpg").is_file():
                items.append((fid, lab, int(lab.get("w") or sel[fid]["w"]), int(lab.get("h") or sel[fid]["h"])))
        out.append((s["role"], sdir, sorted(items, key=lambda x: x[0])))
    out.sort(key=lambda x: 0 if x[0] == "train" else 1)
    return out


def summary(store, oid) -> dict:
    """What Send would transmit (shown in the UI before sending)."""
    parts = collect(store, oid)
    c = {role: len(items) for role, _, items in parts}
    return {"train": c.get("train", 0), "val": c.get("val", 0), "frames": sum(c.values()),
            "bytes": sum((sdir / "selected" / f"{fid}.jpg").stat().st_size for _, sdir, items in parts for fid, *_ in items)}


def _info(name, deflate):
    zi = zipfile.ZipInfo(name, ZDATE)
    zi.compress_type = zipfile.ZIP_DEFLATED if deflate else zipfile.ZIP_STORED
    zi.external_attr = 0o644 << 16
    return zi


def build_package(store, oid, path, submission_id, created, detector_version, max_bytes):
    """Write the submission zip to `path`. Returns (sha256, bytes, submission dict). Raises SendError(422) if unusable."""
    o = store.object_detail(oid)
    parts = collect(store, oid)
    if not any(role == "train" and items for role, _, items in parts):
        raise SendError(422, "nothing to send yet: the training session has no usable labelled frames (record, outline and review it first)")
    sessions, counts = [], {"train": 0, "val": 0}
    for role, _, items in parts:
        if items:
            sessions.append({"role": role, "frames": [{"fid": fid, "w": w, "h": h} for fid, _, w, h in items]})
            counts[role] = len(items)
    counts["frames"] = counts["train"] + counts["val"]
    sub = {"schema_version": SCHEMA_VERSION, "submission_id": submission_id,
           "object": {"name": o["name"], "class_name": o.get("class_name") or o["name"]},
           "detector_version": detector_version, "created": created, "sessions": sessions, "counts": counts}
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(_info("submission.json", True), json.dumps(sub, indent=1, sort_keys=True))
        for role, sdir, items in parts:
            for fid, lab, w, h in items:
                z.writestr(_info(f"{role}/frames/{fid}.jpg", False), (sdir / "selected" / f"{fid}.jpg").read_bytes())
                clean = {k: lab[k] for k in LABEL_KEYS if k in lab}
                clean.update(fid=fid, w=w, h=h)
                z.writestr(_info(f"{role}/labels/{fid}.json", True), json.dumps(clean, sort_keys=True))
            if os.path.getsize(path) > max_bytes:
                raise SendError(413, f"the submission is larger than {max_bytes >> 20} MB")
    size = os.path.getsize(path)
    if size > max_bytes:
        raise SendError(413, f"the submission is larger than {max_bytes >> 20} MB")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest(), size, sub


def _chunks(path):
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            yield b


def upload(cfg, path, size, transport=None) -> tuple:
    """POST the zip. Returns (status_code, body dict|None). Raises SendError(502) when unreachable."""
    from .. import DETECTOR_VERSION
    try:
        with httpx.Client(transport=transport, timeout=httpx.Timeout(cfg.send_timeout_s, connect=10.0), follow_redirects=False,
                          headers={"Authorization": f"Bearer {cfg.client_key}", "User-Agent": f"yolo-cam-detector/{DETECTOR_VERSION}"}) as c:
            r = c.post(cfg.update_url + "/api/updates/submissions", content=_chunks(path),
                       headers={"Content-Type": "application/zip", "Content-Length": str(size)})
    except httpx.HTTPError as e:
        raise SendError(502, f"the update server is not reachable ({type(e).__name__}) - nothing was deleted, try again later") from None
    try:
        body = r.json()
    except ValueError:
        body = None
    return r.status_code, body if isinstance(body, dict) else None


def record_sent(cfg, entry):
    lst = read_json(cfg.sent, []) or []
    lst.insert(0, entry)
    write_json_atomic(cfg.sent, lst[:MAX_SENT])


def sent_list(cfg):
    return read_json(cfg.sent, []) or []


def send(cfg, store, jm, oid, transport=None) -> dict:
    """Build + upload + verify + delete. Returns the "sent" entry. Raises SendError; local data stays on any error."""
    from .. import DETECTOR_VERSION
    if not cfg.can_send():
        raise SendError(503, "sending needs UPDATE_SERVER_URL and UPDATE_CLIENT_KEY on this detector")
    o = store.object_detail(oid)
    if jm.uses(oid):
        raise SendError(409, "a teaching job is still running for this object - wait for it to finish")
    # the submission id is kept until the company confirmed receipt: a retry after a lost reply reuses it
    d = store.odir(oid)
    pend = (read_json(d / "object.json") or {}).get("submission")
    if not (isinstance(pend, dict) and UUID_RE.match(str(pend.get("id") or ""))):
        pend = {"id": str(uuid.uuid4()), "created": now_iso()}
        with store.lock:
            j = read_json(d / "object.json")
            j["submission"] = pend
            write_json_atomic(d / "object.json", j)
    cfg.outbox.mkdir(parents=True, exist_ok=True)
    path = cfg.outbox / f"{pend['id']}.zip"
    try:
        sha, size, sub = build_package(store, oid, path, pend["id"], pend["created"], DETECTOR_VERSION, cfg.max_submission_mb << 20)
        code, body = upload(cfg, path, size, transport)
    finally:
        try:
            path.unlink()
        except OSError:
            pass
    body = body or {}
    if code == 409 and body.get("submission_id") == pend["id"] and body.get("sha256") == sha:
        code = 201                                     # the earlier attempt arrived; the server holds exactly these bytes
    elif code == 409 and body.get("submission_id") == pend["id"]:
        # an earlier attempt with older content arrived under this id: forget the id, the next Send uses a new one
        with store.lock:
            j = read_json(d / "object.json")
            j.pop("submission", None)
            write_json_atomic(d / "object.json", j)
        raise SendError(409, "the company already received an earlier version of this object; press Send again to send the current version")
    if code == 401:
        raise SendError(502, "the update server refused this detector's key (UPDATE_CLIENT_KEY) - nothing was deleted")
    if code not in (200, 201):
        msg = body.get("error") if isinstance(body.get("error"), str) else f"HTTP {code}"
        raise SendError(502 if code >= 500 or code in (404, 503) else (code if code in (409, 413, 422) else 502),
                        f"the update server did not accept the submission: {msg} - nothing was deleted")
    if body.get("submission_id") != pend["id"] or body.get("sha256") != sha:
        raise SendError(502, "the update server's receipt does not match what was sent (submission id / checksum) - nothing was deleted, try again")
    entry = {"submission_id": pend["id"], "name": o["name"], "sent": now_iso(), "received": body.get("received"),
             "frames": sub["counts"]["frames"], "train": sub["counts"]["train"], "val": sub["counts"]["val"], "bytes": size, "sha256": sha}
    record_sent(cfg, entry)
    # confirmed: delete everything of this object (frames, labels, thumbs, jobs)
    jm.forget_object(oid)
    store.delete_object(oid)
    log.info("taught object %r sent as submission %s (%d frames, %d bytes); local data deleted", o["name"], pend["id"], entry["frames"], size)
    return entry
