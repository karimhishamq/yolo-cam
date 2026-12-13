"""Publish to the update server (fake server via httpx.MockTransport), proxy endpoints, unreachable server,
disabled mode, and the same-origin middleware on all state-changing trainer routes."""
import io
import json
import sys
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from app import publish
from app.main import create_app
from test_export import mk_model

FAKE = str(Path(__file__).parent / "fake_worker.py")
PUB = "p" * 24


class FakeUpdateServer:
    def __init__(self):
        self.calls, self.down, self.reply = [], False, None

    def __call__(self, request: httpx.Request):
        self.calls.append(request)
        if self.down:
            raise httpx.ConnectError("refused", request=request)
        if request.headers.get("authorization") != "Bearer " + PUB:
            return httpx.Response(401, json={"error": "invalid or missing publisher key"})
        if self.reply:
            return self.reply
        p, m = request.url.path, request.method
        if m == "POST" and p == "/api/updates/releases":
            return httpx.Response(201, json={"key": "parsed-later", "release": 1})
        if m == "GET" and p == "/api/updates/releases":
            return httpx.Response(200, json={"keys": [{"key": "bottle", "latest": 2, "releases": [{"release": 2}, {"release": 1}]}], "customers": ["c1"]})
        if m == "DELETE" and p == "/api/updates/releases/bottle/2":
            return httpx.Response(200, json={"deleted": {"key": "bottle", "release": 2}})
        if m == "GET" and p == "/api/updates/clients":
            return httpx.Response(200, json={"clients": [{"customer": "c1", "installed": [{"key": "bottle", "release": 1}]}]})
        return httpx.Response(404, json={"error": "release not found"})


@pytest.fixture
def fake():
    return FakeUpdateServer()


@pytest.fixture
def client(cfg, fake):
    cfg.update_url, cfg.publish_key = "http://update-server:8900", PUB
    app = create_app(cfg, worker_cmd=lambda j, r: [sys.executable, FAKE, j["type"], j["dir"]], update_transport=httpx.MockTransport(fake))
    with TestClient(app) as c:
        yield c
    app.state.jm.close()


def _multipart(req: httpx.Request):
    """Decode the fake's received multipart body into ({field: value}, file bytes)."""
    ctype = req.headers["content-type"]
    boundary = ctype.split("boundary=")[1].encode()
    fields, file = {}, None
    for part in req.content.split(b"--" + boundary)[1:-1]:
        head, _, body = part.partition(b"\r\n\r\n")
        body = body[:-2]
        name = head.split(b'name="')[1].split(b'"')[0].decode()
        if b"filename=" in head:
            file = body
        else:
            fields[name] = body.decode()
    return fields, file


def test_publish_builds_package_and_posts_it(client, cfg, fake):
    mk_model(cfg, "m20261210-143005-pen-mouse", name="Pen+Mouse")
    assert client.get("/api/train/publish").json() == {"enabled": True, "server": "http://update-server:8900", "hint": None}
    r = client.post("/api/train/models/m20261210-143005-pen-mouse/publish", json={"notes": "  first  ", "customers": ["c1", " ", "c2"]})
    assert r.status_code == 201, r.text
    req = fake.calls[-1]
    assert req.url.path == "/api/updates/releases" and req.headers["authorization"] == "Bearer " + PUB
    fields, data = _multipart(req)
    assert fields == {"key": "pen-mouse", "notes": "first", "customers": "c1,c2"}                 # key defaults to the name slug
    z = zipfile.ZipFile(io.BytesIO(data))
    assert sorted(z.namelist()) == ["manifest.json", "model.onnx"]                               # the exported package, nothing else
    assert json.loads(z.read("manifest.json"))["id"] == "m20261210-143005-pen-mouse"
    client.post("/api/train/models/m20261210-143005-pen-mouse/publish", json={"key": "my-line"})
    assert _multipart(fake.calls[-1])[0] == {"key": "my-line", "notes": "", "customers": ""}


def test_publish_errors(client, cfg, fake):
    mk_model(cfg, "m1")
    assert client.post("/api/train/models/nope/publish", json={}).status_code == 404
    r = client.post("/api/train/models/m1/publish", json={"key": "Bad Key"})
    assert r.status_code == 422 and "key" in r.json()["error"]
    assert client.post("/api/train/models/m1/publish", json={"notes": "x" * 501}).status_code == 422
    fake.reply = httpx.Response(409, json={"error": "this package is already published as bottle release 1"})
    r = client.post("/api/train/models/m1/publish", json={})
    assert r.status_code == 409 and "already published" in r.json()["error"]
    fake.reply = httpx.Response(422, json={"error": "manifest: bad"})
    assert client.post("/api/train/models/m1/publish", json={}).json() == {"error": "manifest: bad"}
    fake.reply = httpx.Response(500, text="boom")
    assert client.post("/api/train/models/m1/publish", json={}).status_code == 502
    fake.reply = None
    cfg.publish_key = "wrong-" + "x" * 20
    r = client.post("/api/train/models/m1/publish", json={})
    assert r.status_code == 502 and "UPDATE_PUBLISH_KEY" in r.json()["error"]
    cfg.publish_key = PUB
    fake.down = True
    for resp in (client.post("/api/train/models/m1/publish", json={}), client.get("/api/train/publish/releases"),
                 client.get("/api/train/publish/clients"), client.delete("/api/train/publish/releases/bottle/2")):
        assert resp.status_code == 502 and "unreachable" in resp.json()["error"]
    assert (cfg.models / "m1" / "model.onnx").exists()                                         # nothing changed locally


def test_proxy_endpoints(client, fake):
    r = client.get("/api/train/publish/releases").json()
    assert r["keys"][0]["key"] == "bottle" and r["customers"] == ["c1"]
    assert client.delete("/api/train/publish/releases/bottle/2").json() == {"deleted": {"key": "bottle", "release": 2}}
    assert client.delete("/api/train/publish/releases/bottle/9").status_code == 404
    assert client.delete("/api/train/publish/releases/BAD/1").status_code == 404
    assert client.delete("/api/train/publish/releases/bottle/0").status_code == 404
    assert client.get("/api/train/publish/clients").json()["clients"][0]["installed"] == [{"key": "bottle", "release": 1}]
    assert all(c.headers["authorization"] == "Bearer " + PUB for c in fake.calls)


def test_disabled_without_settings(cfg):
    app = create_app(cfg, worker_cmd=lambda j, r: [sys.executable, FAKE, j["type"], j["dir"]])
    with TestClient(app) as c:
        s = c.get("/api/train/publish").json()
        assert s["enabled"] is False and "UPDATE_SERVER_URL" in s["hint"] and "UPDATE_PUBLISH_KEY" in s["hint"]
        mk_model(cfg, "m1")
        assert c.post("/api/train/models/m1/publish", json={}).status_code == 503
        assert c.get("/api/train/publish/releases").status_code == 503
    app.state.jm.close()


def test_key_slug():
    assert publish.key_slug("Pen+Mouse") == "pen-mouse" and publish.key_slug("") == "model" and len(publish.key_slug("x" * 90)) == 40


def test_same_origin_middleware_on_all_state_changing_routes(client, cfg):
    mk_model(cfg, "m1")
    evil, null, same = {"Origin": "https://evil.example"}, {"Origin": "null"}, {"Origin": "http://testserver"}
    for h in (evil, null):
        assert client.delete("/api/train/models/m1", headers=h).status_code == 403
        assert client.post("/api/train/models/m1/publish", json={}, headers=h).status_code == 403
        assert client.post("/api/train/jobs", json={"dataset_id": "d", "name": "x"}, headers=h).status_code == 403
        assert client.post("/api/train/submissions/check", headers=h).status_code == 403
        assert client.post("/api/train/submissions/check", content="x=1", headers={**h, "Content-Type": "text/plain"}).status_code == 403
        assert client.delete("/api/train/objects/x", headers=h).status_code == 403
        r = client.delete("/api/train/publish/releases/bottle/2", headers=h)
        assert r.status_code == 403 and r.json() == {"error": "cross-site request refused"}
    assert client.get("/api/train/models", headers=evil).status_code == 200                    # reads stay open (same as before)
    assert (cfg.models / "m1").exists()
    assert client.delete("/api/train/models/m1", headers=same).status_code == 200
    assert client.delete("/api/train/objects/x", headers=same).status_code == 404                  # passed the check: unknown object
