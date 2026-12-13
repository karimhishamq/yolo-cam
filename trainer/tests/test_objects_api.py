"""Objects taught by customers: import of submissions from a fake update server (httpx.MockTransport), validation,
idempotency, Objects listing / previews / delete, duplicate class names in dsbuild, the dataset build job on imported
objects, removed teaching endpoints, model customers."""
import hashlib
import io
import json
import sys
import time
import uuid
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from imgs import ellipse_poly, frame, jpeg
from app import dsbuild, geom, submissions
from app.dataset import validate_dataset
from app.main import create_app
from app.util import read_json, write_json_atomic

FAKE = str(Path(__file__).parent / "fake_worker.py")
PUB = "p" * 24
P = "/api/train"


def label(fid, cx, status="auto", flags=(), w=320, h=240, **kw):
    poly = [[round(x, 1), round(y, 1)] for x, y in ellipse_poly(cx, 120, 35, 55)]
    return {"fid": fid, "polygon": poly, "bbox": geom.poly_bbox(poly), "area": round(geom.poly_area(poly), 1), "status": status,
            "flags": list(flags), "seed": fid == "000000", "score": 0.9, "w": w, "h": h, **kw}


def make_zip(name="Pen", class_name=None, n_train=10, n_val=6, sid=None, mutate=None, color=(30, 200, 240)):
    sid = sid or str(uuid.uuid4())
    members, sessions = {}, []
    for role, n in (("train", n_train), ("val", n_val)):
        if not n:
            continue
        fr = []
        for i in range(n):
            fid = f"{i:06d}"
            cx = 60 + int(200 * i / n)
            img = frame(i + (50 if role == "val" else 0), obj=(cx, 120), ax=35, ay=55, color=color, bg=None if role == "train" else (90 + 5 * i, 140, 90))
            members[f"{role}/frames/{fid}.jpg"] = jpeg(img)
            members[f"{role}/labels/{fid}.json"] = json.dumps(label(fid, cx, "accepted" if i == 1 else "auto")).encode()
            fr.append({"fid": fid, "w": 320, "h": 240})
        sessions.append({"role": role, "frames": fr})
    meta = {"schema_version": 1, "submission_id": sid, "object": {"name": name, "class_name": class_name or name.lower()},
            "detector_version": "1.1.0", "created": "2026-12-12T10:00:00Z", "sessions": sessions,
            "counts": {"train": n_train, "val": n_val, "frames": n_train + n_val}}
    members["submission.json"] = json.dumps(meta).encode()
    if mutate:
        mutate(members, meta)
        members["submission.json"] = json.dumps(meta).encode()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in members.items():
            z.writestr(k, v)
    return sid, buf.getvalue()


class FakeUpdateServer:
    def __init__(self):
        self.subs = {}           # (customer, id) -> {"zip": bytes, "sha": str, "bad_header": bool}
        self.calls, self.down = [], False

    def add(self, customer, sid, data, sha=None):
        self.subs[(customer, sid)] = {"zip": data, "sha": sha or hashlib.sha256(data).hexdigest()}

    def __call__(self, request: httpx.Request):
        self.calls.append((request.method, request.url.path))
        if self.down:
            raise httpx.ConnectError("refused", request=request)
        if request.headers.get("authorization") != "Bearer " + PUB:
            return httpx.Response(401, json={"error": "invalid or missing publisher key"})
        p, m = request.url.path, request.method
        if m == "GET" and p == "/api/updates/submissions":
            return httpx.Response(200, json={"submissions": [
                {"submission_id": sid, "customer": c, "object": {"name": "x", "class_name": "x"}, "counts": {}, "detector_version": "1.1.0",
                 "created": "2026-12-12T10:00:00Z", "received": "2026-12-12T10:01:00Z", "sha256": v["sha"], "bytes": len(v["zip"]),
                 "fetched": None, "downloads": 0} for (c, sid), v in self.subs.items()]})
        parts = p.split("/")
        if len(parts) >= 6 and parts[3] == "submissions":
            key = (parts[4], parts[5])
            if key not in self.subs:
                return httpx.Response(404, json={"error": "submission not found"})
            if m == "GET" and parts[-1] == "package":
                v = self.subs[key]
                return httpx.Response(200, content=v["zip"], headers={"X-Submission-Sha256": hashlib.sha256(v["zip"]).hexdigest()})
            if m == "DELETE" and len(parts) == 6:
                del self.subs[key]
                return httpx.Response(200, json={"deleted": {"customer": key[0], "submission_id": key[1]}})
        return httpx.Response(404, json={"error": "not found"})


@pytest.fixture
def fake():
    return FakeUpdateServer()


@pytest.fixture
def client(cfg, fake):
    cfg.update_url, cfg.publish_key = "http://update-server:8900", PUB
    app = create_app(cfg, update_transport=httpx.MockTransport(fake))
    with TestClient(app) as c:
        yield c
    app.state.jm.close()


def deletes(fake):
    return [p for m, p in fake.calls if m == "DELETE"]


def test_import_lists_object_and_deletes_remote(client, cfg, fake):
    sid, data = make_zip("Pen", "pen")
    fake.add("acme", sid, data)
    r = client.post(f"{P}/submissions/check")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["errors"] == [] and len(body["imported"]) == 1 and body["imported"][0]["customer"] == "acme"
    assert deletes(fake) == [f"/api/updates/submissions/acme/{sid}"] and not fake.subs
    objs = client.get(f"{P}/objects").json()["objects"]
    assert len(objs) == 1
    o = objs[0]
    assert o["name"] == "Pen" and o["class_name"] == "pen" and o["customer"] == "acme" and o["submission_id"] == sid
    assert o["received"] == "2026-12-12T10:01:00Z" and o["source"] == "submission"
    roles = {s["role"]: s for s in o["sessions"]}
    assert roles["train"]["frames"] == 10 and roles["train"]["selected"] == 10 and roles["train"]["auto"] == 9 and roles["train"]["accepted"] == 1
    assert roles["val"]["labelled"] == 6 and o["sessions"][0]["role"] == "train"
    assert len(o["samples"]) == 8 and o["samples"][0]["sid"] == roles["train"]["id"]
    s0 = o["samples"][0]
    base = f"{P}/objects/{o['id']}/sessions/{s0['sid']}"
    assert client.get(f"{base}/thumbs/{s0['fid']}.jpg").headers["content-type"] == "image/jpeg"
    assert client.get(f"{base}/preview/{s0['fid']}.jpg?w=160").status_code == 200
    assert client.get(f"{base}/frames/{s0['fid']}.jpg").status_code == 200
    assert client.get(f"{base}/labels").json()["summary"]["total"] == 10
    sd = cfg.objects / o["id"] / "sessions" / s0["sid"]
    assert (sd / "selected" / "index.json").exists() and (sd / "thumbs" / "000000.jpg").exists()
    assert set(read_json(sd / "labels" / "000000.json")) <= set(submissions.LABEL_KEYS)
    assert read_json(cfg.data / "imports.json")[sid]["object_id"] == o["id"]
    assert not list(cfg.objects.glob(".tmp-*")) and not list((cfg.data / ".incoming").glob("*"))
    st = client.get(f"{P}/submissions").json()
    assert st["enabled"] and st["imported_total"] == 1 and st["last_check"] and st["last_error"] is None and st["recent"][0]["submission_id"] == sid
    # deleted remotely too late / listed again: never imported twice, only deleted again
    fake.add("acme", sid, data)
    r2 = client.post(f"{P}/submissions/check").json()
    assert r2["imported"] == [] and len(client.get(f"{P}/objects").json()["objects"]) == 1 and not fake.subs
    assert len(deletes(fake)) == 2
    # delete the object
    assert client.delete(f"{P}/objects/{o['id']}").json() == {"deleted": o["id"]}
    assert client.get(f"{P}/objects").json()["objects"] == []


def test_sha_mismatch_and_invalid_submissions_are_not_imported(client, cfg, fake):
    sid, data = make_zip()
    fake.add("acme", sid, data, sha="0" * 64)
    bad = {}

    def extra(m, meta): m["notes.txt"] = b"hi"
    def trav(m, meta): m["../evil.json"] = b"{}"
    def too_large(m, meta):
        m["train/labels/000002.json"] = json.dumps(label("000002", 100, "auto", ["too_large"])).encode()
    def missing_label(m, meta): del m["val/labels/000001.json"]
    def bad_jpeg(m, meta): m["train/frames/000004.jpg"] = b"GIF89a" + b"0" * 300
    for k, mut in (("extra", extra), ("trav", trav), ("too_large", too_large), ("missing", missing_label), ("jpeg", bad_jpeg)):
        s, d = make_zip(mutate=mut)
        bad[k] = s
        fake.add("beta", s, d)
    def bad_uuid(m, meta): meta["submission_id"] = "NOT-A-UUID"
    s, d = make_zip(mutate=bad_uuid)
    fake.add("beta", s, d)
    r = client.post(f"{P}/submissions/check").json()
    assert r["imported"] == [] and len(r["errors"]) == 7
    assert any("checksum" in e for e in r["errors"])
    assert any("unexpected member 'notes.txt'" in e for e in r["errors"]) and any("too_large" in e for e in r["errors"])
    assert any("evil" in e for e in r["errors"]) and any("submission_id" in e for e in r["errors"])
    assert deletes(fake) == [] and len(fake.subs) == 7                                  # left on the server for a human
    assert client.get(f"{P}/objects").json()["objects"] == [] and not list(cfg.objects.iterdir())
    assert client.get(f"{P}/submissions").json()["last_error"]


def test_unreachable_and_not_configured(client, cfg, fake):
    fake.down = True
    r = client.post(f"{P}/submissions/check")
    assert r.status_code == 502 and "unreachable" in r.json()["error"]
    assert client.get(f"{P}/submissions").json()["last_error"]
    cfg.publish_key = "wrong-" + "x" * 20
    fake.down = False
    r = client.post(f"{P}/submissions/check")
    assert r.status_code == 502 and "UPDATE_PUBLISH_KEY" in r.json()["error"]
    cfg.publish_key = ""
    r = client.post(f"{P}/submissions/check")
    assert r.status_code == 503 and "UPDATE_PUBLISH_KEY" in r.json()["error"]
    assert client.get(f"{P}/submissions").json()["enabled"] is False


def test_validate_submission_unit(tmp_path):
    sid, data = make_zip(n_val=0)
    p = tmp_path / "s.zip"
    p.write_bytes(data)
    meta, sess = submissions.validate_submission(p)
    assert meta["submission_id"] == sid and list(sess) == ["train"] and len(sess["train"]) == 10
    p.write_bytes(b"not a zip")
    with pytest.raises(submissions.SubmissionError):
        submissions.validate_submission(p)
    def wrong_wh(m, meta): meta["sessions"][0]["frames"][0]["w"] = 640
    _, d = make_zip(mutate=wrong_wh)
    p.write_bytes(d)
    with pytest.raises(submissions.SubmissionError):
        submissions.validate_submission(p)


def test_dsbuild_from_imported_objects_disambiguates_class_names(cfg):
    ids = []
    for cust, color in (("acme", (30, 200, 240)), ("beta", (200, 60, 60))):
        _, data = make_zip("Pen", "pen", n_train=12, n_val=6, color=color)
        p = cfg.data / f"{cust}.zip"
        p.write_bytes(data)
        ids.append(submissions.import_submission(cfg, p, cust, "2026-12-12T10:01:00Z")["id"])
    # a third "Pen" while "pen" and "pen2" exist -> "pen3"; the name the customer typed is kept as taught_name
    p = cfg.data / "gamma.zip"
    p.write_bytes(make_zip("Pen", "pen", n_train=12, n_val=6)[1])
    third = submissions.import_submission(cfg, p, "gamma", "2026-12-12T10:02:00Z")
    assert (third["name"], third["class_name"], third["taught_name"]) == ("Pen3", "pen3", "pen")
    b = dsbuild.run_build(cfg, {"object_ids": ids, "name": "pens", "dataset_id": "dp", "imgsz": 320, "seed": 2,
                                "augmentation": {"copy_paste_per_image": 1, "bg_only_fraction": 0.1}}, lambda *a: None)
    rep = validate_dataset(cfg.datasets / "dp")
    assert rep["ok"], rep["errors"]
    assert rep["names"] == ["pen", "pen2"] and b["classes"] == ["pen", "pen2"] and b["customers"] == ["acme", "beta"]
    assert b["counts"]["original_train_images"] == 24 and b["counts"]["val_images"] == 12
    # a single object keeps its plain class name
    b1 = dsbuild.run_build(cfg, {"object_ids": ids[:1], "name": "pen", "dataset_id": "d1", "imgsz": 320,
                                 "augmentation": {"copy_paste_per_image": 0, "bg_only_fraction": 0}}, lambda *a: None)
    assert b1["classes"] == ["pen"] and b1["customers"] == ["acme"]
    assert dsbuild.class_names([{"id": "a-1", "name": "Pen"}, {"id": "b-2", "name": "pen"}, {"id": "c-3", "name": "pen2"}]) == ["Pen", "pen2", "pen22"]
    assert submissions.unique_name("cup", {"Cup", "cup2", "CUP3"}) == "cup4" and submissions.unique_name("x" * 40, {"x" * 40}) == "x" * 39 + "2"


def wait_job(c, jid, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"{P}/jobs/{jid}").json()
        if j["state"] in ("done", "failed", "cancelled", "interrupted"):
            return j
        time.sleep(0.2)
    raise AssertionError("job timeout")


def test_dataset_build_job_on_imported_object(client, cfg, fake):
    sid, data = make_zip("Bottle", "bottle", n_train=12, n_val=6)
    fake.add("acme", sid, data)
    oid = client.post(f"{P}/submissions/check").json()["imported"][0]["object_id"]
    r = client.post(f"{P}/datasets/build", json={"object_ids": [oid], "name": "My set", "imgsz": 320, "seed": 3,
                                                 "augmentation": {"copy_paste_multiplier": 2, "bg_only_fraction": 0.1}})
    assert r.status_code == 201, r.text
    j = wait_job(client, r.json()["id"])
    assert j["state"] == "done", j
    did = j["result"]["dataset_id"]
    assert client.get(f"{P}/datasets/{did}/validate").json()["ok"]
    assert client.get(f"{P}/datasets/{did}").json()["customers"] == ["acme"]
    assert client.get(f"{P}/datasets/{did}/contact.jpg").headers["content-type"] == "image/jpeg"
    # the model trained from it carries the customers (publish dialog prefill)
    from test_export import mk_model
    mk_model(cfg, "m1")
    meta = read_json(cfg.models / "m1" / "meta.json")
    write_json_atomic(cfg.models / "m1" / "meta.json", {**meta, "dataset_id": did})
    ms = client.get(f"{P}/models").json()["models"]
    assert ms[0]["customers"] == ["acme"]
    assert client.delete(f"{P}/datasets/{did}").json() == {"deleted": did}
    assert client.get(f"{P}/models").json()["models"][0]["customers"] == []
    assert client.post(f"{P}/datasets/build", json={"object_ids": ["nope"]}).status_code == 404


def test_removed_teaching_endpoints_are_gone(client):
    assert client.post(f"{P}/objects", json={"name": "x"}).status_code in (404, 405)
    for path in ("/objects/a/sessions", "/objects/a/sessions/b/frames", "/objects/a/sessions/b/finish", "/objects/a/sessions/b/seed",
                 "/objects/a/sessions/b/propagate", "/objects/a/sessions/b/labels/bulk", "/sam/stop"):
        assert client.post(P + path, json={}).status_code in (404, 405), path
    assert client.patch(f"{P}/objects/a/sessions/b/labels/000001", json={"status": "accepted"}).status_code in (404, 405)
    assert client.get(f"{P}/sam").status_code == 404
    assert "sam" not in client.get(f"{P}/status").json()


def test_path_traversal_rejected(client):
    for bad in ("%2e%2e", "a%2f..%2f..", "..%5c..", "x" * 90, ".tmp-x"):
        assert client.get(f"{P}/objects/{bad}").status_code in (404, 422)
        assert client.delete(f"{P}/datasets/{bad}").status_code in (404, 422)


def test_poll_thread_starts_only_when_configured(cfg, fake):
    cfg.submissions_poll_s = 60
    app = create_app(cfg, update_transport=httpx.MockTransport(fake))      # no update_url / key -> no thread
    with TestClient(app):
        assert app.state.importer._thread is None
    app.state.jm.close()
    cfg.update_url, cfg.publish_key = "http://update-server:8900", PUB
    app = create_app(cfg, update_transport=httpx.MockTransport(fake))
    with TestClient(app):
        assert app.state.importer._thread is not None
    assert app.state.importer._stop.is_set()
    app.state.jm.close()


def test_api_still_light():
    import app.main  # noqa
    assert "torch" not in sys.modules and "ultralytics" not in sys.modules
