"""Remote model updates (app.updates) against a fake update server (httpx.MockTransport): check, apply, rollback,
sha mismatch, same-key cleanup, manual imports untouched, disabled mode, same-origin, unreachable server."""
import hashlib
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app import DETECTOR_VERSION
from app.install_model import install
from app.server import Settings, create_app
from conftest import make_onnx, make_package

KEY = "k" * 24
URL = "http://updates.test"


class FakeServer:
    """Minimal stand-in for update-server: releases per key, visibility = all, same offer/list rules."""

    def __init__(self):
        self.rel = {}            # key -> {n: {"zip": bytes, "sha": str, "notes": str, "model_id": str}}
        self.checks, self.corrupt, self.down = [], set(), False

    def add(self, key, n, zbytes, model_id, notes=""):
        self.rel.setdefault(key, {})[n] = {"zip": zbytes, "sha": hashlib.sha256(zbytes).hexdigest(), "notes": notes, "model_id": model_id}

    def _entry(self, key, n):
        r = self.rel[key][n]
        return {"release": n, "model_id": r["model_id"], "name": key, "version": str(n), "classes": ["bottle", "cup"], "imgsz": 480,
                "task": "segment", "published": "2026-12-10T12:00:00Z", "notes": r["notes"], "package_bytes": len(r["zip"]),
                "package_sha256": r["sha"]}

    def __call__(self, request: httpx.Request):
        if self.down:
            raise httpx.ConnectError("down", request=request)
        if request.headers.get("authorization") != "Bearer " + KEY:
            return httpx.Response(401, json={"error": "invalid or missing client key"})
        if request.method == "POST" and request.url.path == "/api/updates/check":
            body = json.loads(request.content)
            self.checks.append(body)
            have = {i["key"]: i["release"] for i in body["installed"]}
            models, lists = [], []
            for key, rels in sorted(self.rel.items()):
                if not rels:
                    continue
                latest = max(rels)
                if have.get(key) is None or have[key] < latest:
                    models.append({**self._entry(key, latest), "key": key, "kind": "new" if key not in have else "update",
                                   "installed_release": have.get(key)})
                if key in have:
                    lists.append({"key": key, "installed_release": have[key], "latest": latest,
                                  "releases": [self._entry(key, n) for n in sorted(rels, reverse=True)]})
            return httpx.Response(200, json={"customer": "c1", "server_time": "t", "check_interval_s": 3600, "models": models,
                                             "releases": lists, "software": None})
        parts = request.url.path.split("/")
        if request.method == "GET" and len(parts) == 7 and parts[-1] == "package":
            key, n = parts[4], int(parts[5])
            r = self.rel.get(key, {}).get(n)
            if r is None:
                return httpx.Response(404, json={"error": "release not found"})
            data = r["zip"]
            if (key, n) in self.corrupt:
                data = data[:-10] + b"X" * 10
            return httpx.Response(200, content=data, headers={"Content-Type": "application/zip"})
        return httpx.Response(404, json={"error": "Not Found"})


@pytest.fixture
def env(tmp_path):
    fast = make_onnx(tmp_path / "fast.onnx", size=640, names=None, cls=0)
    acc = make_onnx(tmp_path / "acc.onnx", size=640, names=None, cls=2)
    s = Settings(data=tmp_path / "data", builtin={"fast": str(fast), "accurate": str(acc)}, threads=1,
                 update_url=URL, update_key=KEY, update_min_manual_s=0, update_start_delay_s=3600)
    return s, tmp_path


@pytest.fixture
def fake():
    return FakeServer()


@pytest.fixture
def client(env, fake):
    s, _ = env
    with TestClient(create_app(s, update_transport=httpx.MockTransport(fake))) as c:
        yield c


def pkg(tmp, mid, version="1"):
    return make_package(tmp / f"{mid}.zip", tmp, id=mid, version=version).read_bytes()


def apply(c, key, release=None, headers=None):
    return c.post(f"/api/detect/updates/{key}/apply", json={"release": release} if release else None, headers=headers or {})


def customs(c):
    return {m["model_id"]: m for m in c.get("/api/detect/models").json()["models"] if m["kind"] == "custom"}


def test_disabled_without_url(env):
    s, _ = env
    s.update_url = ""
    with TestClient(create_app(s)) as c:
        v = c.get("/api/detect/updates").json()
        assert v["enabled"] is False and v["available"] == [] and v["models"] == []
        assert c.get("/api/detect/models").json()["updates"] is False
        assert c.post("/api/detect/updates/check").status_code == 404
        assert apply(c, "pen-mouse").status_code == 404


def test_check_reports_installed_and_lists_available(client, fake, env):
    s, tmp = env
    fake.add("pen-mouse", 1, pkg(tmp, "m1-pen"), "m1-pen", notes="first")
    assert client.get("/api/detect/updates").json()["last_check"] is None
    r = client.post("/api/detect/updates/check")
    assert r.status_code == 200, r.text
    v = r.json()
    assert v["enabled"] and v["last_error"] is None and v["last_check"] and v["check_interval_s"] == 3600
    assert [(a["key"], a["release"], a["kind"], a["notes"]) for a in v["available"]] == [("pen-mouse", 1, "new", "first")]
    assert fake.checks[-1] == {"detector_version": DETECTOR_VERSION, "installed": [], "detector_base": None, "software_running": "builtin"}


def test_apply_update_rollback_and_cleanup(client, fake, env):
    s, tmp = env
    manual = install(make_package(tmp / "man.zip", tmp, id="manual-1"), root=s.data / "models")      # manual import, no key
    fake.add("pen-mouse", 1, pkg(tmp, "m1-pen", "1"), "m1-pen")
    client.post("/api/detect/updates/check")
    r = apply(client, "pen-mouse")
    assert r.status_code == 201, r.text
    inst = r.json()["installed"]
    assert inst["id"] == "custom:m1-pen" and inst["key"] == "pen-mouse" and inst["release"] == 1 and inst["source"] == "update"
    assert r.json()["updates"]["available"] == []                              # refreshed after the install
    info = json.loads((s.data / "models" / "m1-pen" / "install.json").read_text())
    assert info["key"] == "pen-mouse" and info["release"] == 1 and info["source"] == "update"
    assert fake.checks[-1]["installed"] == [{"key": "pen-mouse", "release": 1, "model_id": "m1-pen", "version": "1"}]
    # release 2 (retrained: new manifest id, same key) -> offered as update; applying removes release 1
    fake.add("pen-mouse", 2, pkg(tmp, "m2-pen", "2"), "m2-pen", notes="better")
    v = client.post("/api/detect/updates/check").json()
    assert [(a["kind"], a["release"], a["installed_release"]) for a in v["available"]] == [("update", 2, 1)]
    assert apply(client, "pen-mouse").json()["installed"]["model_id"] == "m2-pen"
    m = customs(client)
    assert set(m) == {"m2-pen", "manual-1"} and m["manual-1"]["key"] is None                # manual import untouched
    v = client.get("/api/detect/updates").json()
    assert v["available"] == [] and len(v["models"]) == 1
    pm = v["models"][0]
    assert pm["key"] == "pen-mouse" and pm["installed_release"] == 2 and pm["latest"] == 2
    assert [(x["release"], x["installed"]) for x in pm["releases"]] == [(2, True), (1, False)]
    # rollback to release 1: installed first, then release 2 removed; recorded in install.json
    r = apply(client, "pen-mouse", 1)
    assert r.status_code == 201, r.text
    assert set(customs(client)) == {"m1-pen", "manual-1"}
    info = json.loads((s.data / "models" / "m1-pen" / "install.json").read_text())
    assert info["release"] == 1 and info["rollback_from"] == 2 and info["previous_release"] == 2
    v = client.get("/api/detect/updates").json()
    assert v["models"][0]["installed_release"] == 1 and v["models"][0]["rollback_from"] == 2
    assert [(a["release"], a["kind"], a["rolled_back"]) for a in v["available"]] == [(2, "update", True)]   # still offered, neutral
    assert apply(client, "pen-mouse", 1).status_code == 409                                  # already installed
    assert manual["id"] in customs(client)
    assert not [p.name for p in (s.data / "models").iterdir() if p.name.startswith(".")]    # no temp leftovers


def test_sha_mismatch_and_unknown_release_leave_install_untouched(client, fake, env):
    s, tmp = env
    fake.add("pen-mouse", 1, pkg(tmp, "m1-pen"), "m1-pen")
    fake.add("pen-mouse", 2, pkg(tmp, "m2-pen"), "m2-pen")
    client.post("/api/detect/updates/check")
    assert apply(client, "pen-mouse", 2).status_code == 201
    client.post("/api/detect/updates/check")
    fake.corrupt.add(("pen-mouse", 1))
    r = apply(client, "pen-mouse", 1)                                                       # rollback with a bad download
    assert r.status_code == 422 and "checksum" in r.json()["error"]
    assert set(customs(client)) == {"m2-pen"}                                                # release 2 untouched
    assert apply(client, "pen-mouse", 7).status_code == 404                                  # not offered
    assert apply(client, "other-key").status_code == 404
    assert apply(client, "BAD_KEY").status_code == 404
    assert client.post("/api/detect/updates/pen-mouse/apply", json={"release": "x"}).status_code == 422
    assert client.post("/api/detect/updates/pen-mouse/apply", content=b"nope").status_code == 400
    del fake.rel["pen-mouse"][1]                                                             # unpublished after the check
    r = apply(client, "pen-mouse", 1)
    assert r.status_code == 404 and "no longer available" in r.json()["error"]
    assert set(customs(client)) == {"m2-pen"}
    assert not [p.name for p in (s.data / "models").iterdir() if p.name.startswith(".")]


def test_invalid_package_rejected_by_installer(client, fake, env):
    s, tmp = env
    bad = make_package(tmp / "bad.zip", tmp, id="bad", imgsz=640).read_bytes()             # imgsz != ONNX input
    fake.add("bad", 1, bad, "bad")
    client.post("/api/detect/updates/check")
    r = apply(client, "bad")
    assert r.status_code == 422 and "imgsz" in r.json()["error"] and customs(client) == {}


def test_same_origin_busy_and_rate_limit(client, fake, env):
    s, tmp = env
    fake.add("pen-mouse", 1, pkg(tmp, "m1-pen"), "m1-pen")
    evil = {"Origin": "https://evil.example"}
    assert client.post("/api/detect/updates/check", headers=evil).status_code == 403
    client.post("/api/detect/updates/check")
    assert apply(client, "pen-mouse", headers=evil).status_code == 403 and customs(client) == {}
    up = client.app.state.updater
    up._apply_lock.locked = lambda: True
    assert apply(client, "pen-mouse").status_code == 409
    del up._apply_lock.locked
    assert apply(client, "pen-mouse", headers={"Origin": "http://testserver"}).status_code == 201
    up.min_manual_s = 60
    assert client.post("/api/detect/updates/check").status_code == 429


def test_unreachable_or_refused_server_keeps_detector_running(client, fake, env):
    fake.down = True
    v = client.post("/api/detect/updates/check").json()
    assert v["enabled"] and "unreachable" in v["last_error"] and v["available"] == []
    assert client.get("/api/detect/health").status_code in (200, 503)
    fake.down = False
    client.app.state.updater.client_key = "wrong-" + "x" * 20
    v = client.post("/api/detect/updates/check").json()
    assert "UPDATE_CLIENT_KEY" in v["last_error"]


def test_settings_from_env(monkeypatch):
    monkeypatch.setenv("UPDATE_SERVER_URL", " http://u:8900/ ")
    monkeypatch.setenv("UPDATE_CLIENT_KEY", "abc")
    monkeypatch.setenv("UPDATE_CHECK_S", "30")
    s = Settings.from_env()
    assert s.update_url == "http://u:8900/" and s.update_key == "abc" and s.update_check_s == 30
    from app.updates import Updater
    u = Updater("http://u/", "", None, None, None, check_s=1)
    assert u.url == "http://u" and u.interval() == 10 and u.config_error == "UPDATE_CLIENT_KEY is not set"
    assert Updater("ftp://x", "k", None, None, None).config_error.startswith("UPDATE_SERVER_URL")
    assert Updater("", "k", None, None, None).enabled is False
