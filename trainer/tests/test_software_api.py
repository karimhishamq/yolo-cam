"""Trainer software updates API (/api/train/system*, app/software.py) against a fake update server (httpx.MockTransport):
listing with the PUBLISHER key, base compatibility, download + verify + stage + switch request, refusals (signature,
checksum, other base, other kind), job-running block, no job start while switching, same-origin, pruning."""
import hashlib
import importlib
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.config import Config
from app.main import create_app
from launcher import swpkg
from sw_helpers import BASE, keypair, make_pkg

PUBKEY = "p" * 24
URL = "http://updates.test"
# The real built-in version is V1 (nothing can be older). These tests run the trainer as built-in V10 so that V1..V6 are
# OLDER versions (revert, prune) and V77..V92 newer ones; V10 vs V6/V90 also checks numeric ordering.
TRAINER_VERSION = "V10"


@pytest.fixture(autouse=True)
def builtin_v10(monkeypatch):
    for name in ("app", "app.software", "app.main"):
        monkeypatch.setattr(importlib.import_module(name), "TRAINER_VERSION", TRAINER_VERSION)


class FakeServer:
    """Publisher-key endpoints of the update server for trainer versions."""

    def __init__(self):
        self.sw = {}                  # version -> {"zip", "sha", "base", "notes"}
        self.lists, self.down, self.corrupt, self.downloads = 0, False, set(), []

    def add(self, version, zbytes, base=BASE, notes=""):
        self.sw[version] = {"zip": zbytes, "sha": hashlib.sha256(zbytes).hexdigest(), "base": base, "notes": notes}

    def __call__(self, request: httpx.Request):
        if self.down:
            raise httpx.ConnectError("down", request=request)
        if request.headers.get("authorization") != "Bearer " + PUBKEY:
            return httpx.Response(401, json={"error": "invalid or missing publisher key"})
        parts = request.url.path.split("/")
        if request.method == "GET" and request.url.path == "/api/updates/trainer-software":
            self.lists += 1
            vs = [{"kind": "trainer", "version": v, "requires_base": r["base"], "notes": r["notes"], "published": "2026-12-14T10:00:00Z",
                   "package_sha256": r["sha"], "package_bytes": len(r["zip"]), "customers": []} for v, r in self.sw.items()]
            vs.append({"version": "../../evil", "requires_base": BASE, "package_sha256": "0" * 64, "package_bytes": 1})  # junk
            vs.append({"kind": "detector", "version": "V95", "requires_base": BASE, "package_sha256": "0" * 64, "package_bytes": 1})
            return httpx.Response(200, json={"versions": vs, "signature_check": False})
        if request.method == "GET" and len(parts) == 6 and parts[3] == "trainer-software" and parts[5] == "package":
            r = self.sw.get(parts[4])
            if r is None:
                return httpx.Response(404, json={"error": "version not found"})
            self.downloads.append(parts[4])
            data = r["zip"][:-10] + b"X" * 10 if parts[4] in self.corrupt else r["zip"]
            return httpx.Response(200, content=data, headers={"Content-Type": "application/zip"})
        return httpx.Response(404, json={"error": "Not Found"})


@pytest.fixture
def keys():
    return keypair()


@pytest.fixture
def env(tmp_path, keys):
    c = Config(data=tmp_path / "data", weights=tmp_path / "w", threads=1, kill_grace_s=1.0, update_url=URL, publish_key=PUBKEY,
               software_pubkey=keys[1], software_base=BASE, software_launcher=True, software_builtin_version=TRAINER_VERSION)
    c.ensure()
    return c, tmp_path


@pytest.fixture
def fake():
    return FakeServer()


def app_client(cfg, fake):
    return TestClient(create_app(cfg, update_transport=httpx.MockTransport(fake)))


@pytest.fixture
def client(env, fake):
    with app_client(env[0], fake) as c:
        yield c


def pkg(tmp, key, version, base=BASE, kind="trainer"):
    return make_pkg(tmp / f"sw-{kind}-{version}-{base}.zip", key, version, base=base, kind=kind).read_bytes()


def layout(env):
    return swpkg.Layout(env[0].data, "trainer")


def fake_job(client, jtype="train", name="pens"):
    jm = client.app.state.jm
    jm.jobs["train-x"] = {"id": "train-x", "type": jtype, "state": "training", "phase": "epoch 3/60", "params": {"name": name},
                          "created": "2026-12-14T10:00:00Z", "progress": {}}
    return jm


def test_disabled_without_public_key_still_shows_versions(env, fake):
    cfg, _ = env
    cfg.software_pubkey = ""
    with app_client(cfg, fake) as c:
        v = c.get("/api/train/system").json()
        assert v["enabled"] is False and "TRAINER_SOFTWARE_PUBKEY" in v["reason"]
        assert v["version"] == TRAINER_VERSION and v["builtin_version"] == TRAINER_VERSION and v["running"] == "builtin"
        r = c.post("/api/train/system/apply", json={"version": "builtin"})
        assert r.status_code == 409 and "TRAINER_SOFTWARE_PUBKEY" in r.json()["error"]


@pytest.mark.parametrize("change,needle", [({"software_launcher": False}, "launcher"), ({"software_base": None}, "base id"),
                                           ({"software_pubkey": "AAAA"}, "invalid")])
def test_disabled_reasons(env, fake, change, needle):
    cfg, _ = env
    for k, v in change.items():
        setattr(cfg, k, v)
    with app_client(cfg, fake) as c:
        v = c.get("/api/train/system").json()
        assert v["enabled"] is False and needle in v["reason"]


def test_check_lists_trainer_versions_with_the_publisher_key(client, fake, env, keys):
    cfg, tmp = env
    fake.add("V90", pkg(tmp, keys[0], "V90"), notes="newest")
    fake.add("V91", pkg(tmp, keys[0], "V91", base="other-base"), base="other-base")
    fake.add("V4", pkg(tmp, keys[0], "V4"))
    fake.add(TRAINER_VERSION, pkg(tmp, keys[0], TRAINER_VERSION))
    v = client.get("/api/train/system").json()
    assert v["enabled"] and v["available"] == [] and v["update_available"] is None and v["server"] is True
    assert v["job_running"] is None and v["blocked"] is None
    r = client.post("/api/train/system/check")
    assert r.status_code == 200, r.text
    v = r.json()
    av = {a["version"]: a for a in v["available"]}
    assert list(av) == ["V91", "V90", TRAINER_VERSION, "V4"]               # junk and non-trainer entries dropped
    assert av["V90"]["installable"] and av["V90"]["notes"] == "newest" and av["V4"]["installable"]
    assert not av["V91"]["installable"] and "new trainer installation" in av["V91"]["reason"]
    assert not av[TRAINER_VERSION]["installable"] and "running" in av[TRAINER_VERSION]["reason"]
    assert v["update_available"]["version"] == "V90" and v["last_check"] and v["check_error"] is None


def test_check_errors(env, fake):
    cfg, _ = env
    fake.down = True
    with app_client(cfg, fake) as c:
        r = c.post("/api/train/system/check")
        assert r.status_code == 502 and "unreachable" in r.json()["error"]
        assert "unreachable" in c.get("/api/train/system").json()["check_error"]
    fake.down = False
    cfg.publish_key = "wrong-key-" + "x" * 20
    with app_client(cfg, fake) as c:
        r = c.post("/api/train/system/check")
        assert r.status_code == 502 and "publisher key" in r.json()["error"]


def test_apply_downloads_verifies_stages_and_requests_switch(client, fake, env, keys):
    cfg, tmp = env
    fake.add("V90", pkg(tmp, keys[0], "V90"))
    client.post("/api/train/system/check")
    r = client.post("/api/train/system/apply", json={"version": "V90"})
    assert r.status_code == 202, r.text
    assert r.json()["switching_to"] == "V90" and r.json()["system"]["switching"]["target"] == "V90"
    lay = layout(env)
    assert lay.read_request()["target"] == "V90"
    assert swpkg.verify_dir(lay.versions / "V90", swpkg.load_public_key(keys[1]), BASE, module="trainer")["version"] == "V90"
    assert not list(lay.downloads.iterdir())
    assert [i["version"] for i in client.get("/api/train/system").json()["installed"]] == ["V90"]
    # no job can start while the switch is pending (the launcher is about to stop this process)
    jm = client.app.state.jm
    with pytest.raises(Exception) as e:
        jm.start("benchmark", {})
    assert "switching to version V90" in str(e.value) and jm.active_id() is None
    r = client.post("/api/train/benchmark", json={})
    assert r.status_code == 409 and "switching to version V90" in r.json()["error"], r.text
    # a second switch while this one is pending -> 409
    r = client.post("/api/train/system/apply", json={"version": "builtin"})
    assert r.status_code == 409 and "in progress" in r.json()["error"]
    # the launcher picked it up and is trying it: still busy
    lay.take_request()
    lay.write_state({**swpkg.default_state(), "pending": "V90"})
    assert client.get("/api/train/system").json()["switching"]["phase"] == "starting"
    assert client.post("/api/train/system/apply", json={"version": "builtin"}).status_code == 409


def test_blocked_while_a_job_runs(client, fake, env, keys):
    """Switching is refused (409) while a dataset build, training or benchmark runs: a training is never killed."""
    cfg, tmp = env
    fake.add("V90", pkg(tmp, keys[0], "V90"))
    client.post("/api/train/system/check")
    for jtype, needle in (("train", "A training (pens) is running"), ("dataset", "A dataset build"), ("benchmark", "A benchmark")):
        jm = fake_job(client, jtype)
        v = client.get("/api/train/system").json()
        assert v["job_running"]["id"] == "train-x" and v["job_running"]["type"] == jtype and needle in v["blocked"]
        r = client.post("/api/train/system/apply", json={"version": "V90"})
        assert r.status_code == 409 and needle in r.json()["error"] and "blocked" in r.json()["error"]
        assert client.post("/api/train/system/apply", json={"version": "builtin"}).status_code == 409
        del jm.jobs["train-x"]
    lay = layout(env)
    assert lay.read_request() is None and lay.installed() == [] and fake.downloads == []
    assert client.get("/api/train/system").json()["blocked"] is None
    assert client.post("/api/train/system/apply", json={"version": "V90"}).status_code == 202


def test_refusals(client, fake, env, keys):
    cfg, tmp = env
    other, _ = keypair()
    fake.add("V90", pkg(tmp, other, "V90"))                     # not signed by the company key
    fake.add("V91", pkg(tmp, keys[0], "V91"))
    fake.corrupt.add("V91")
    fake.add("V92", pkg(tmp, keys[0], "V92", base="other-base"), base="other-base")
    fake.add("V93", pkg(tmp, keys[0], "V93", kind="detector"))  # a DETECTOR package served as a trainer version
    client.post("/api/train/system/check")
    r = client.post("/api/train/system/apply", json={"version": "V90"})
    assert r.status_code == 422 and "signature" in r.json()["error"]
    r = client.post("/api/train/system/apply", json={"version": "V91"})
    assert r.status_code == 422 and "checksum" in r.json()["error"]
    r = client.post("/api/train/system/apply", json={"version": "V92"})
    assert r.status_code == 409 and "new trainer installation" in r.json()["error"]
    r = client.post("/api/train/system/apply", json={"version": "V93"})
    assert r.status_code == 422 and "detector package" in r.json()["error"]
    assert client.post("/api/train/system/apply", json={"version": "V77"}).status_code == 404
    assert client.post("/api/train/system/apply", json={"version": "../x"}).status_code == 422
    assert client.post("/api/train/system/apply", content=b"nope").status_code == 422
    r = client.post("/api/train/system/apply", json={"version": "builtin"})
    assert r.status_code == 409 and "already running" in r.json()["error"]
    assert client.post("/api/train/system/apply", json={"version": TRAINER_VERSION}).status_code == 409
    r = client.post("/api/train/system/apply", json={"version": "V91"}, headers={"Origin": "http://evil.test"})
    assert r.status_code == 403
    assert client.post("/api/train/system/check", headers={"Origin": "http://evil.test"}).status_code == 403
    assert client.post("/api/train/system/check", headers={"Origin": "http://testserver"}).status_code == 200
    lay = layout(env)
    assert lay.installed() == [] and lay.read_request() is None and not list(lay.downloads.iterdir())
    assert client.app.state.software.applying is None


def test_installed_version_switches_without_the_update_server(client, fake, env, keys):
    cfg, tmp = env
    fake.add("V90", pkg(tmp, keys[0], "V90"))
    client.post("/api/train/system/check")
    assert client.post("/api/train/system/apply", json={"version": "V90"}).status_code == 202
    lay = layout(env)
    lay.take_request()
    fake.down = True
    assert client.post("/api/train/system/apply", json={"version": "V90"}).status_code == 202
    assert fake.downloads == ["V90"]


def test_revert_to_builtin_and_failure_from_launcher_state(env, fake):
    cfg, _ = env
    cfg.software_running = "V90"
    lay = layout(env)
    lay.write_state({**swpkg.default_state(), "current": "V90", "last_failure": {"version": "V91", "reason": "did not become healthy within 60 s",
                                                                                  "time": "t", "rolled_back_to": "V90"},
                     "failures": [{"version": "V91", "reason": "x", "time": "t"}]})
    with app_client(cfg, fake) as c:
        v = c.get("/api/train/system").json()
        assert v["running"] == "V90" and v["last_failure"]["version"] == "V91" and v["last_failure"]["rolled_back_to"] == "V90"
        r = c.post("/api/train/system/apply", json={"version": "builtin"})
        assert r.status_code == 202 and lay.read_request()["target"] == "builtin"


def test_prune_keeps_newest_and_protected(client, fake, env, keys):
    cfg, tmp = env
    lay = layout(env)
    pub = swpkg.load_public_key(keys[1])
    for v in ("V1", "V2", "V3", "V4", "V5", "V6"):
        lay.install_zip(make_pkg(tmp / f"p{v}.zip", keys[0], v), pub, BASE)
    lay.write_state({**swpkg.default_state(), "previous": "V1"})
    fake.add("V90", pkg(tmp, keys[0], "V90"))
    client.post("/api/train/system/check")
    assert client.post("/api/train/system/apply", json={"version": "V90"}).status_code == 202
    assert lay.installed() == ["V90", "V6", "V5", "V4", "V1"]      # 5 kept; V1 is `previous`


def test_no_update_server(env, fake):
    cfg, _ = env
    cfg.update_url = ""
    with app_client(cfg, fake) as c:
        v = c.get("/api/train/system").json()
        assert v["enabled"] and v["server"] is False and v["available"] == [] and v["check_interval_s"] == 0
        assert c.post("/api/train/system/check").status_code == 503
        assert c.post("/api/train/system/apply", json={"version": "V90"}).status_code == 404


def test_health_reports_version(client):
    h = client.get("/api/train/health").json()
    assert h["ok"] and h["version"] == TRAINER_VERSION and h["running"] == "builtin"
