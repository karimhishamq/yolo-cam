"""Send = submission package -> fake update server (httpx.MockTransport) -> verified receipt -> local data deleted.
Errors (unreachable, refused key, 4xx/5xx, wrong receipt) leave everything in place."""
import hashlib
import io
import json
import zipfile

import httpx
import pytest

from teach_helpers import KEY, P, client, labelled_object, make_app


class FakeUpdates:
    def __init__(self):
        self.received, self.mode, self.calls = {}, "ok", 0

    def __call__(self, request: httpx.Request):
        self.calls += 1
        if self.mode == "down":
            raise httpx.ConnectError("refused", request=request)
        if request.headers.get("authorization") != "Bearer " + KEY:
            return httpx.Response(401, json={"error": "invalid or missing client key"})
        assert request.method == "POST" and request.url.path == "/api/updates/submissions"
        assert request.headers["content-type"] == "application/zip"
        body = request.read()
        assert int(request.headers["content-length"]) == len(body)
        sha = hashlib.sha256(body).hexdigest()
        sid = json.loads(zipfile.ZipFile(io.BytesIO(body)).read("submission.json"))["submission_id"]
        if self.mode == "500":
            return httpx.Response(500, text="boom")
        if self.mode == "422":
            return httpx.Response(422, json={"error": "invalid submission: polygon"})
        if self.mode == "wrongsha":
            return httpx.Response(201, json={"submission_id": sid, "sha256": "0" * 64, "received": "t"})
        if sid in self.received:
            return httpx.Response(409, json={"error": "already received", "submission_id": sid, "sha256": self.received[sid][0]})
        self.received[sid] = (sha, body)
        if self.mode == "lost":                       # stored, but the reply never reaches the detector
            raise httpx.ReadTimeout("lost", request=request)
        return httpx.Response(201, json={"submission_id": sid, "sha256": sha, "bytes": len(body), "received": "2026-12-13T10:00:00Z", "customer": "c1"})


@pytest.fixture
def fake():
    return FakeUpdates()


@pytest.fixture
def env(tmp_path, fake):
    app = make_app(tmp_path, fake_worker=True, transport=httpx.MockTransport(fake))
    with client(app) as c:
        yield c, app.state.teach


STAT = {1: ("rejected", ["lost"]), 2: ("auto", ["too_large"]), 3: ("accepted", ["too_large"]), 4: ("auto", ["edge_touch"])}


def test_send_builds_the_package_uploads_and_deletes_local_data(env, fake):
    c, t = env
    oid, sids = labelled_object(t["store"], "Pen", n=8, statuses=STAT)
    t["jobs"].start("select", {"object_id": oid, "session_id": sids["train"], "name": "x"})
    for _ in range(100):
        if not t["jobs"].active_id():
            break
        import time; time.sleep(0.1)
    pv = c.get(f"{P}/objects/{oid}/send").json()
    assert pv["train"] == 6 and pv["val"] == 6 and pv["frames"] == 12
    r = c.post(f"{P}/objects/{oid}/send")
    assert r.status_code == 201, r.text
    sent = r.json()["sent"]
    sha, body = fake.received[sent["submission_id"]]
    assert sent["sha256"] == sha and sent["frames"] == 12 and sent["train"] == 6 and sent["val"] == 6 and sent["name"] == "Pen"
    z = zipfile.ZipFile(io.BytesIO(body))
    names = sorted(z.namelist())
    assert names[-1] == "val/labels/000007.json" and "submission.json" in names
    tr = sorted(n.split("/")[-1][:-4] for n in names if n.startswith("train/frames/"))
    assert tr == ["000000", "000003", "000004", "000005", "000006", "000007"]      # rejected + auto/too_large left out
    assert {n.replace("frames/", "labels/").replace(".jpg", ".json") for n in names if "/frames/" in n} == {n for n in names if "/labels/" in n}
    sub = json.loads(z.read("submission.json"))
    assert sub["schema_version"] == 1 and sub["submission_id"] == sent["submission_id"] and len(sub["submission_id"]) == 36
    assert sub["object"] == {"name": "Pen", "class_name": "Pen"} and sub["counts"] == {"train": 6, "val": 6, "frames": 12}
    from app import DETECTOR_VERSION
    assert sub["detector_version"] == DETECTOR_VERSION and [s["role"] for s in sub["sessions"]] == ["train", "val"]
    assert sub["sessions"][0]["frames"][0] == {"fid": "000000", "w": 320, "h": 240}
    lab = json.loads(z.read("train/labels/000003.json"))
    assert lab["status"] == "accepted" and lab["flags"] == ["too_large"] and len(lab["polygon"]) >= 3 and lab["w"] == 320
    assert z.read("train/frames/000000.jpg")[:3] == b"\xff\xd8\xff"
    assert all(i.date_time == (2020, 1, 1, 0, 0, 0) for i in z.infolist())
    # local data is gone (frames, labels, thumbs, jobs), the Sent list remembers it, the outbox is empty
    assert c.get(f"{P}/objects/{oid}").status_code == 404
    assert not (t["cfg"].objects / oid).exists() and c.get(f"{P}/jobs").json()["jobs"] == []
    assert c.get(f"{P}/sent").json()["sent"][0]["submission_id"] == sent["submission_id"]
    assert not list(t["cfg"].outbox.glob("*"))
    assert c.get(f"{P}/status").json()["sent"] == 1


@pytest.mark.parametrize("mode,code,text", [("down", 502, "not reachable"), ("500", 502, "HTTP 500"), ("422", 422, "polygon"),
                                            ("wrongsha", 502, "does not match")])
def test_failures_keep_the_local_data(env, fake, mode, code, text):
    c, t = env
    oid, _ = labelled_object(t["store"], "Pen")
    fake.mode = mode
    r = c.post(f"{P}/objects/{oid}/send")
    assert r.status_code == code and text in r.json()["error"] and "nothing was deleted" in r.json()["error"]
    assert c.get(f"{P}/objects/{oid}").status_code == 200 and c.get(f"{P}/sent").json()["sent"] == []
    assert not list(t["cfg"].outbox.glob("*"))
    fake.mode = "ok"                                                                         # retry works
    assert c.post(f"{P}/objects/{oid}/send").status_code == 201
    assert c.get(f"{P}/objects/{oid}").status_code == 404


def test_refused_key(tmp_path, fake):
    with client(make_app(tmp_path, transport=httpx.MockTransport(fake), key="wrong-key-" + "x" * 20)) as c:
        oid, _ = labelled_object(c.app.state.teach["store"], "Pen")
        r = c.post(f"{P}/objects/{oid}/send")
        assert r.status_code == 502 and "UPDATE_CLIENT_KEY" in r.json()["error"]
        assert c.get(f"{P}/objects/{oid}").status_code == 200


def test_lost_reply_retry_is_confirmed_by_the_same_checksum(env, fake):
    c, t = env
    oid, _ = labelled_object(t["store"], "Pen")
    fake.mode = "lost"
    assert c.post(f"{P}/objects/{oid}/send").status_code == 502
    assert len(fake.received) == 1 and c.get(f"{P}/objects/{oid}").status_code == 200
    fake.mode = "ok"
    r = c.post(f"{P}/objects/{oid}/send")                       # same id + identical bytes -> 409 with matching sha = receipt
    assert r.status_code == 201 and len(fake.received) == 1 and r.json()["sent"]["submission_id"] in fake.received
    assert c.get(f"{P}/objects/{oid}").status_code == 404


def test_changed_object_after_a_lost_reply_gets_a_new_id(env, fake):
    c, t = env
    oid, sids = labelled_object(t["store"], "Pen")
    fake.mode = "lost"
    c.post(f"{P}/objects/{oid}/send")
    fake.mode = "ok"
    assert c.patch(f"{P}/objects/{oid}/sessions/{sids['train']}/labels/000001", json={"status": "rejected"}).status_code == 200
    r = c.post(f"{P}/objects/{oid}/send")
    assert r.status_code == 409 and "Send again" in r.json()["error"]
    r = c.post(f"{P}/objects/{oid}/send")
    assert r.status_code == 201 and len(fake.received) == 2


def test_nothing_to_send_and_deterministic_package(env, tmp_path):
    c, t = env
    o = t["store"].create_object("Empty")
    assert c.post(f"{P}/objects/{o['id']}/send").status_code == 422
    oid, _ = labelled_object(t["store"], "Pen")
    from app.teach import submit
    a = submit.build_package(t["store"], oid, tmp_path / "a.zip", "11111111-2222-4333-8444-555555555555", "t", "1", 1 << 30)
    b = submit.build_package(t["store"], oid, tmp_path / "b.zip", "11111111-2222-4333-8444-555555555555", "t", "1", 1 << 30)
    assert a[0] == b[0] and (tmp_path / "a.zip").read_bytes() == (tmp_path / "b.zip").read_bytes()
    with pytest.raises(submit.SendError) as e:
        submit.build_package(t["store"], oid, tmp_path / "c.zip", "11111111-2222-4333-8444-555555555555", "t", "1", 10_000)
    assert e.value.status == 413
