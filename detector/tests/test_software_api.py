"""Detector software updates API (/api/detect/system*, app/software.py) against a fake update server
(httpx.MockTransport): listing, base compatibility, download + verify + stage + switch request, refusals, pruning."""
import hashlib
import importlib
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.server import Settings, create_app
from launcher import swpkg
from conftest import make_onnx
from sw_helpers import BASE, keypair, make_pkg

KEY = "k" * 24
URL = "http://updates.test"
# The real built-in version is V1 (nothing can be older). These tests run the detector as built-in V10 so that V1..V6 are
# OLDER versions (revert, prune) and V77..V92 newer ones; V10 vs V6/V90 also checks numeric (not text) ordering.
DETECTOR_VERSION = "V10"


@pytest.fixture(autouse=True)
def builtin_v10(monkeypatch):
    for name in ("app", "app.software", "app.server", "app.updates"):
        monkeypatch.setattr(importlib.import_module(name), "DETECTOR_VERSION", DETECTOR_VERSION)


class FakeServer:
    def __init__(self):
        self.sw = {}                  # version -> {"zip", "sha", "base", "notes"}
        self.checks, self.down, self.corrupt, self.downloads = [], False, set(), []

    def add(self, version, zbytes, base=BASE, notes=""):
        self.sw[version] = {"zip": zbytes, "sha": hashlib.sha256(zbytes).hexdigest(), "base": base, "notes": notes}

    def __call__(self, request: httpx.Request):
        if self.down:
            raise httpx.ConnectError("down", request=request)
        if request.headers.get("authorization") != "Bearer " + KEY:
            return httpx.Response(401, json={"error": "invalid or missing client key"})
        if request.method == "POST" and request.url.path == "/api/updates/check":
            body = json.loads(request.content)
            self.checks.append(body)
            avail = [{"version": v, "requires_base": r["base"], "notes": r["notes"], "published": "2026-12-14T10:00:00Z",
                      "package_sha256": r["sha"], "package_bytes": len(r["zip"])} for v, r in self.sw.items()]
            avail.append({"version": "../../evil", "requires_base": BASE, "package_sha256": "0" * 64, "package_bytes": 1})  # junk: dropped
            return httpx.Response(200, json={"customer": "c1", "server_time": "t", "check_interval_s": 3600, "models": [],
                                             "releases": [], "software": {"current": body.get("detector_version"), "available": avail}})
        parts = request.url.path.split("/")
        if request.method == "GET" and len(parts) == 6 and parts[3] == "software" and parts[5] == "package":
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
    fast = make_onnx(tmp_path / "fast.onnx", size=640, names=None, cls=0)
    acc = make_onnx(tmp_path / "acc.onnx", size=640, names=None, cls=2)
    s = Settings(data=tmp_path / "data", builtin={"fast": str(fast), "accurate": str(acc)}, threads=1,
                 update_url=URL, update_key=KEY, update_min_manual_s=0, update_start_delay_s=3600,
                 software_pubkey=keys[1], software_base=BASE, software_launcher=True, software_builtin_version=DETECTOR_VERSION)
    return s, tmp_path


@pytest.fixture
def fake():
    return FakeServer()


def app_client(s, fake, teach_busy=None):
    app = create_app(s, update_transport=httpx.MockTransport(fake))
    if teach_busy:
        app.state.teach["jobs"].active_id = lambda: teach_busy
    return TestClient(app)


@pytest.fixture
def client(env, fake):
    with app_client(env[0], fake) as c:
        yield c


def pkg(tmp, key, version, base=BASE):
    return make_pkg(tmp / f"sw-{version}-{base}.zip", key, version, base=base).read_bytes()


def layout(env):
    return swpkg.Layout(env[0].data)


def test_disabled_without_public_key_still_shows_versions(env, fake):
    s, _ = env
    s.software_pubkey = ""
    with app_client(s, fake) as c:
        v = c.get("/api/detect/system").json()
        assert v["enabled"] is False and "DETECTOR_SOFTWARE_PUBKEY" in v["reason"]
        assert v["version"] == DETECTOR_VERSION and v["builtin_version"] == DETECTOR_VERSION and v["running"] == "builtin"
        r = c.post("/api/detect/system/apply", json={"version": "builtin"})
        assert r.status_code == 409 and "DETECTOR_SOFTWARE_PUBKEY" in r.json()["error"]


@pytest.mark.parametrize("change,needle", [({"software_launcher": False}, "launcher"), ({"software_base": None}, "base id"),
                                           ({"software_pubkey": "AAAA"}, "invalid")])
def test_disabled_reasons(env, fake, change, needle):
    s, _ = env
    for k, v in change.items():
        setattr(s, k, v)
    with app_client(s, fake) as c:
        v = c.get("/api/detect/system").json()
        assert v["enabled"] is False and needle in v["reason"]


def test_check_lists_versions_with_installability(client, fake, env, keys):
    s, tmp = env
    fake.add("V90", pkg(tmp, keys[0], "V90"), notes="newest")
    fake.add("V91", pkg(tmp, keys[0], "V91", base="other-base"), base="other-base")
    fake.add("V4", pkg(tmp, keys[0], "V4"))
    fake.add(DETECTOR_VERSION, pkg(tmp, keys[0], DETECTOR_VERSION))
    v = client.get("/api/detect/system").json()
    assert v["enabled"] and v["available"] == [] and v["update_available"] is None and v["server"] is True
    r = client.post("/api/detect/system/check")
    assert r.status_code == 200, r.text
    assert fake.checks[-1]["detector_base"] == BASE and fake.checks[-1]["software_running"] == "builtin"
    v = r.json()
    av = {a["version"]: a for a in v["available"]}
    assert list(av) == ["V91", "V90", DETECTOR_VERSION, "V4"]
    assert av["V90"]["installable"] and av["V90"]["notes"] == "newest" and av["V4"]["installable"]
    assert not av["V91"]["installable"] and "new detector installation" in av["V91"]["reason"]
    assert not av[DETECTOR_VERSION]["installable"] and "running" in av[DETECTOR_VERSION]["reason"]
    assert v["update_available"]["version"] == "V90"          # newest INSTALLABLE newer version
    assert v["switching"] is None and v["last_failure"] is None


def test_failed_version_is_not_offered_again(client, fake, env, keys):
    s, tmp = env
    fake.add("V90", pkg(tmp, keys[0], "V90"))
    fake.add("V80", pkg(tmp, keys[0], "V80"))
    lay = layout(env)
    st = lay.read_state()
    st["failures"] = [{"version": "V90", "reason": "exited with code 1 while starting", "time": "2026-12-14T11:56:17Z",
                       "rolled_back_to": "builtin"}]
    st["last_failure"] = None                               # e.g. the customer moved on to another version since
    lay.write_state(st)
    v = client.post("/api/detect/system/check").json()
    av = {a["version"]: a for a in v["available"]}
    assert av["V90"]["failed"]["reason"].startswith("exited") and av["V90"]["installable"]   # still selectable
    assert av["V80"]["failed"] is None and v["update_available"]["version"] == "V80"         # never re-offered


def test_apply_downloads_verifies_stages_and_requests_switch(client, fake, env, keys):
    s, tmp = env
    fake.add("V90", pkg(tmp, keys[0], "V90"))
    client.post("/api/detect/system/check")
    r = client.post("/api/detect/system/apply", json={"version": "V90"})
    assert r.status_code == 202, r.text
    assert r.json()["switching_to"] == "V90" and r.json()["system"]["switching"]["target"] == "V90"
    lay = layout(env)
    assert lay.read_request()["target"] == "V90"
    assert swpkg.verify_dir(lay.versions / "V90", swpkg.load_public_key(keys[1]), BASE)["version"] == "V90"
    assert not list(lay.downloads.iterdir())
    v = client.get("/api/detect/system").json()
    assert [i["version"] for i in v["installed"]] == ["V90"]
    # a second switch while this one is pending -> 409
    r = client.post("/api/detect/system/apply", json={"version": "builtin"})
    assert r.status_code == 409 and "in progress" in r.json()["error"]
    # the launcher picked it up and is trying it: still busy
    lay.take_request()
    lay.write_state({**swpkg.default_state(), "pending": "V90"})
    assert client.get("/api/detect/system").json()["switching"]["phase"] == "starting"
    assert client.post("/api/detect/system/apply", json={"version": "builtin"}).status_code == 409


def test_installed_version_switches_without_the_update_server(client, fake, env, keys):
    s, tmp = env
    fake.add("V90", pkg(tmp, keys[0], "V90"))
    client.post("/api/detect/system/check")
    assert client.post("/api/detect/system/apply", json={"version": "V90"}).status_code == 202
    lay = layout(env)
    lay.take_request()
    fake.down = True
    assert client.post("/api/detect/system/apply", json={"version": "V90"}).status_code == 202
    assert fake.downloads == ["V90"]


def test_tampered_installed_copy_is_downloaded_again(client, fake, env, keys):
    s, tmp = env
    fake.add("V90", pkg(tmp, keys[0], "V90"))
    client.post("/api/detect/system/check")
    client.post("/api/detect/system/apply", json={"version": "V90"})
    lay = layout(env)
    lay.take_request()
    (lay.versions / "V90" / "app" / "server.py").write_text("evil = 1\n")
    assert client.post("/api/detect/system/apply", json={"version": "V90"}).status_code == 202
    assert fake.downloads == ["V90", "V90"]
    assert (lay.versions / "V90" / "app" / "server.py").read_text() != "evil = 1\n"


def test_refusals(client, fake, env, keys):
    s, tmp = env
    other, _ = keypair()
    fake.add("V90", pkg(tmp, other, "V90"))                     # not signed by the company key
    fake.add("V91", pkg(tmp, keys[0], "V91"))
    fake.corrupt.add("V91")
    fake.add("V92", pkg(tmp, keys[0], "V92", base="other-base"), base="other-base")
    client.post("/api/detect/system/check")
    r = client.post("/api/detect/system/apply", json={"version": "V90"})
    assert r.status_code == 422 and "signature" in r.json()["error"]
    r = client.post("/api/detect/system/apply", json={"version": "V91"})
    assert r.status_code == 422 and "checksum" in r.json()["error"]
    r = client.post("/api/detect/system/apply", json={"version": "V92"})
    assert r.status_code == 409 and "new detector installation" in r.json()["error"]
    assert client.post("/api/detect/system/apply", json={"version": "V77"}).status_code == 404
    assert client.post("/api/detect/system/apply", json={"version": "../x"}).status_code == 422
    assert client.post("/api/detect/system/apply", content=b"nope").status_code == 400
    r = client.post("/api/detect/system/apply", json={"version": "builtin"})
    assert r.status_code == 409 and "already running" in r.json()["error"]
    r = client.post("/api/detect/system/apply", json={"version": DETECTOR_VERSION})
    assert r.status_code == 409
    r = client.post("/api/detect/system/apply", json={"version": "V91"}, headers={"Origin": "http://evil.test"})
    assert r.status_code == 403
    assert client.post("/api/detect/system/check", headers={"Origin": "http://evil.test"}).status_code == 403
    lay = layout(env)
    assert lay.installed() == [] and lay.read_request() is None and not list(lay.downloads.iterdir())


def test_revert_to_builtin_from_installed_version(env, fake):
    s, _ = env
    s.software_running = "V90"
    with app_client(s, fake) as c:
        v = c.get("/api/detect/system").json()
        assert v["running"] == "V90"
        r = c.post("/api/detect/system/apply", json={"version": "builtin"})
        assert r.status_code == 202 and layout(env).read_request()["target"] == "builtin"


def test_blocked_while_a_teaching_job_runs(env, fake):
    with app_client(env[0], fake, teach_busy="selec-1") as c:
        r = c.post("/api/detect/system/apply", json={"version": "builtin"})
        assert r.status_code == 409 and "teaching job" in r.json()["error"]


def test_last_failure_from_launcher_state(client, env):
    lay = layout(env)
    lay.write_state({**swpkg.default_state(), "last_failure": {"version": "V90", "reason": "did not become healthy within 60 s",
                                                               "time": "t", "rolled_back_to": "builtin"}})
    v = client.get("/api/detect/system").json()
    assert v["last_failure"]["version"] == "V90" and v["last_failure"]["rolled_back_to"] == "builtin"


def test_prune_keeps_newest_and_protected(client, fake, env, keys):
    s, tmp = env
    lay = layout(env)
    pub = swpkg.load_public_key(keys[1])
    for v in ("V1", "V2", "V3", "V4", "V5", "V6"):
        lay.install_zip(make_pkg(tmp / f"p{v}.zip", keys[0], v), pub, BASE)
    lay.write_state({**swpkg.default_state(), "previous": "V1"})
    fake.add("V90", pkg(tmp, keys[0], "V90"))
    client.post("/api/detect/system/check")
    assert client.post("/api/detect/system/apply", json={"version": "V90"}).status_code == 202
    assert lay.installed() == ["V90", "V6", "V5", "V4", "V1"]      # 5 kept; V1 is `previous`


def test_no_update_server(env, fake):
    s, _ = env
    s.update_url = ""
    with app_client(s, fake) as c:
        v = c.get("/api/detect/system").json()
        assert v["enabled"] and v["server"] is False and v["available"] == []
        assert c.post("/api/detect/system/check").status_code == 404
        assert c.post("/api/detect/system/apply", json={"version": "V90"}).status_code == 404


def test_legacy_version_names_are_ignored(client, fake, env, keys):
    """Directories / state entries / offers named like the old x.y.z scheme (e.g. left on a test VM) are not versions:
    never listed, offered, pruned or switched to; nothing crashes."""
    s, tmp = env
    lay = layout(env)
    lay.ensure()
    pub = swpkg.load_public_key(keys[1])
    lay.install_zip(make_pkg(tmp / "v4.zip", keys[0], "V4"), pub, BASE)
    for legacy in ("1.2.1", "1.2.2"):                       # a complete old-style install (copied tree, old name)
        d = lay.versions / legacy
        d.mkdir()
        (d / "manifest.json").write_text(json.dumps({"version": legacy, "requires_base": BASE}))
        (d / "app").mkdir()
    lay.write_state({**swpkg.default_state(), "current": "1.2.2", "previous": "1.2.1", "pending": "1.2.1",
                     "last_failure": {"version": "1.2.1", "reason": "old", "time": "t", "rolled_back_to": "1.2.2"},
                     "failures": [{"version": "1.2.1", "reason": "old", "time": "t"}]})
    fake.sw["1.2.3"] = {"zip": b"x", "sha": "0" * 64, "base": BASE, "notes": ""}    # a legacy offer from the server
    v = client.post("/api/detect/system/check").json()
    assert [i["version"] for i in v["installed"]] == ["V4"]
    assert [a["version"] for a in v["available"]] == []
    assert v["previous"] is None and v["switching"] is None and v["last_failure"]["version"] == "1.2.1"
    for bad in ("1.2.1", "1.2.3", "v4", "V04"):
        r = client.post("/api/detect/system/apply", json={"version": bad})
        assert r.status_code == 422 and "V2" in r.json()["error"], (bad, r.text)
    assert client.post("/api/detect/system/apply", json={"version": "V4"}).status_code == 202
    assert lay.read_request()["target"] == "V4"
    assert (lay.versions / "1.2.1").is_dir() and (lay.versions / "1.2.2").is_dir()   # left alone
