"""Update server API: auth, publish validation, visibility, check logic (new/update/up-to-date/release lists), download,
unpublish, client check-ins, path/id validation."""
import hashlib
import io
import json
import os
import sys
import zipfile

os.environ.setdefault("UPDATE_NO_AUTOAPP", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from fastapi.testclient import TestClient

from app.server import Settings, create_app, parse_client_keys
from app.store import key_slug

PUB = "pub-" + "p" * 20
KA, KB = "key-a-" + "a" * 20, "key-b-" + "b" * 20
P = {"Authorization": "Bearer " + PUB}
A = {"Authorization": "Bearer " + KA}
B = {"Authorization": "Bearer " + KB}


def package(mid="m20261209-133357-pen-mouse", name="Pen+Mouse", onnx=b"onnx-bytes", extra=None, **kw):
    m = {"schema_version": 1, "id": mid, "name": name, "version": mid[1:16].replace("-", "."), "classes": ["pen", "mouse"],
         "imgsz": 480, "task": "segment", "sha256": hashlib.sha256(onnx).hexdigest()}
    m.update(kw)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("model.onnx", onnx)
        z.writestr("manifest.json", m if isinstance(m, str) else json.dumps(m))
        for k, v in (extra or {}).items():
            z.writestr(k, v)
    return buf.getvalue()


@pytest.fixture
def settings(tmp_path):
    return Settings(data=tmp_path / "data", publish_key=PUB, client_keys=parse_client_keys(f"custA:{KA},custB:{KB}"))


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def publish(c, data, headers=P, **form):
    return c.post("/api/updates/releases", files={"file": ("p.zip", data, "application/zip")}, data=form, headers=headers)


def check(c, installed=(), headers=A, version="V1"):
    return c.post("/api/updates/check", json={"detector_version": version, "installed": list(installed)}, headers=headers)


# ---------------- config / auth ----------------
def test_parse_client_keys_and_settings_validation(tmp_path):
    assert parse_client_keys(" a:k1 , b.c-d:k2,") == {"k1": "a", "k2": "b.c-d"}
    for bad in ("nokey", "a:", "../x:k", "a:k1,a:k2", "a:k,b:k"):
        with pytest.raises(ValueError):
            parse_client_keys(bad)
    with pytest.raises(ValueError):
        create_app(Settings(data=tmp_path, publish_key="short"))
    with pytest.raises(ValueError):
        create_app(Settings(data=tmp_path, publish_key=PUB, client_keys={PUB: "x"}))
    with pytest.raises(ValueError):
        create_app(Settings(data=tmp_path, client_keys={"short": "x"}))


def test_unconfigured_routes_answer_503_health_ok(tmp_path):
    with TestClient(create_app(Settings(data=tmp_path / "d"))) as c:
        h = c.get("/api/updates/health").json()
        assert h["ok"] and h["publish_configured"] is False and h["customers"] == 0
        assert c.get("/api/updates/releases", headers=P).status_code == 503
        r = c.post("/api/updates/check", json={}, headers=A)
        assert r.status_code == 503 and "UPDATE_CLIENT_KEYS" in r.json()["error"]


def test_auth_required_and_roles_separated(client):
    for h in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": PUB}, A):
        assert client.get("/api/updates/releases", headers=h).status_code == 401
        assert client.get("/api/updates/clients", headers=h).status_code == 401
        assert publish(client, package(), headers=h).status_code == 401
        assert client.delete("/api/updates/releases/x/1", headers=h).status_code == 401
    r = client.post("/api/updates/check", json={}, headers=P)              # publisher key is not a client key
    assert r.status_code == 401 and r.json()["error"] and r.headers["www-authenticate"] == "Bearer"
    assert client.post("/api/updates/check", json={}).status_code == 401
    assert client.get("/api/updates/releases/x/1/package", headers=P).status_code == 401
    assert check(client).json()["customer"] == "custA"
    assert check(client, headers=B).json()["customer"] == "custB"
    assert client.get("/api/updates/nope").json() == {"error": "Not Found"}


# ---------------- publish ----------------
def test_publish_stores_release_and_409_on_duplicates(client, settings):
    r = publish(client, package(), notes="first")
    assert r.status_code == 201, r.text
    rel = r.json()
    assert rel["key"] == "pen-mouse" and rel["release"] == 1 and rel["notes"] == "first" and rel["customers"] == []
    assert rel["manifest"]["id"] == "m20261209-133357-pen-mouse" and rel["manifest"]["classes"] == ["pen", "mouse"]
    assert rel["manifest"]["onnx_bytes"] == len(b"onnx-bytes") and rel["published"].endswith("Z") and rel["warnings"] == []
    z = package()
    assert rel["package_sha256"] == hashlib.sha256(z).hexdigest() and rel["package_bytes"] == len(z)
    d = settings.data / "releases" / "pen-mouse" / "1"
    assert sorted(os.listdir(d)) == ["package.zip", "release.json"] and (d / "package.zip").read_bytes() == z
    assert publish(client, z).status_code == 409                                       # identical package
    r = publish(client, package(extra=None, created="other"))                         # same model id, re-exported
    assert r.status_code == 409 and "already published" in r.json()["error"]
    r = publish(client, package("m20261215-101010-pen-mouse", onnx=b"v2"), key="pen-mouse", customers="custA, custA,ghost")
    assert r.status_code == 201 and r.json()["release"] == 2 and r.json()["customers"] == ["custA", "ghost"]
    assert "ghost" in r.json()["warnings"][0]
    assert publish(client, package("m3", name="Helmets", onnx=b"h")).json()["key"] == "helmets"
    lst = client.get("/api/updates/releases", headers=P).json()
    assert [k["key"] for k in lst["keys"]] == ["helmets", "pen-mouse"] and lst["customers"] == ["custA", "custB"]
    pm = lst["keys"][1]
    assert pm["latest"] == 2 and [x["release"] for x in pm["releases"]] == [2, 1]
    assert not [p for p in (settings.data / ".tmp").iterdir()]                         # no upload leftovers


def test_publish_rejects_bad_input(client, settings):
    bad = {"not a zip": b"nope", "unexpected entry": package(extra={"best.pt": b"x"}), "unsafe path": package(extra={"../x": b"x"}),
           "schema_version": package(schema_version=2), "'id'": package(mid="../evil"), "classes": package(classes=[]),
           "sha256": package(sha256="0" * 64), "imgsz": package(imgsz=True)}
    for msg, z in bad.items():
        r = publish(client, z)
        assert r.status_code == 422 and msg in r.json()["error"], (msg, r.text)
    nm = io.BytesIO()
    with zipfile.ZipFile(nm, "w") as zf:
        zf.writestr("model.onnx", b"x")
    assert "no manifest.json" in publish(client, nm.getvalue()).json()["error"]
    assert publish(client, package(), key="Bad_Key").status_code == 422
    assert publish(client, package(), key="-x").status_code == 422
    assert publish(client, package(), notes="x" * 501).status_code == 422
    assert publish(client, package(), customers="ok,../evil").status_code == 422
    assert publish(client, b"").status_code == 400
    assert client.post("/api/updates/releases", content=b"x", headers={**P, "Content-Type": "application/zip"}).status_code == 415
    assert client.post("/api/updates/releases", files={"other": ("a", b"x")}, headers=P).status_code == 400
    assert client.get("/api/updates/releases", headers=P).json()["keys"] == []


def test_publish_size_limit(settings):
    settings.max_package_mb = 1
    with TestClient(create_app(settings)) as c:
        r = publish(c, package(onnx=os.urandom(3 << 20)))
        assert r.status_code == 413 and "error" in r.json()


def test_key_slug():
    assert key_slug("Pen+Mouse") == "pen-mouse" and key_slug("  Héllo  Wörld ") == "h-llo-w-rld"
    assert key_slug("") == "model" and key_slug("+++") == "model" and len(key_slug("a" * 99)) == 40


# ---------------- check / visibility ----------------
def test_check_new_update_up_to_date_and_visibility(client):
    publish(client, package())                                                          # pen-mouse r1, all customers
    publish(client, package("m2-pen-mouse", onnx=b"v2"), key="pen-mouse", customers="custB", notes="B only")    # r2 B only
    publish(client, package("m-helmet", name="Helmets", onnx=b"h"), customers="custB")                         # helmets r1 B only
    a = check(client).json()
    assert a["check_interval_s"] == 21600 and a["software"] == {"current": "V1", "base": None, "available": []} and a["server_time"].endswith("Z")
    assert [(m["key"], m["release"], m["kind"], m["installed_release"]) for m in a["models"]] == [("pen-mouse", 1, "new", None)]
    m = a["models"][0]
    assert m["name"] == "Pen+Mouse" and m["classes"] == ["pen", "mouse"] and m["package_sha256"] and m["package_bytes"] > 0
    assert m["model_id"] == "m20261209-133357-pen-mouse" and a["releases"] == []
    assert check(client, [{"key": "pen-mouse", "release": 1}]).json()["models"] == []                  # up to date
    b = check(client, [{"key": "pen-mouse", "release": 1, "model_id": "m20261209-133357-pen-mouse", "version": "x"}], headers=B).json()
    got = {m["key"]: m for m in b["models"]}
    assert got["pen-mouse"]["kind"] == "update" and got["pen-mouse"]["release"] == 2 and got["pen-mouse"]["installed_release"] == 1
    assert got["pen-mouse"]["notes"] == "B only" and got["helmets"]["kind"] == "new"
    # release lists for installed keys (rollback): all visible releases, newest first
    assert [(v["key"], v["installed_release"], v["latest"], [r["release"] for r in v["releases"]]) for v in b["releases"]] == [("pen-mouse", 1, 2, [2, 1])]
    r1 = b["releases"][0]["releases"][1]
    assert r1["model_id"] == "m20261209-133357-pen-mouse" and r1["package_sha256"] and r1["published"] and "notes" in r1
    # a customer on release 2 (newer than anything A can see) is offered nothing and sees only visible releases
    a2 = check(client, [{"key": "pen-mouse", "release": 2}]).json()
    assert a2["models"] == [] and [r["release"] for r in a2["releases"][0]["releases"]] == [1] and a2["releases"][0]["latest"] == 1
    # junk entries are ignored, malformed bodies refused
    assert check(client, [{"key": "../x", "release": 1}, {"key": "pen-mouse", "release": "1"}, 5]).json()["models"][0]["kind"] == "new"
    assert client.post("/api/updates/check", json=[1], headers=A).status_code == 422
    assert client.post("/api/updates/check", json={"installed": "x"}, headers=A).status_code == 422
    assert client.post("/api/updates/check", content=b"not json", headers=A).status_code == 200


def test_check_interval_setting(settings):
    settings.check_interval_s = 30
    with TestClient(create_app(settings)) as c:
        assert check(c).json()["check_interval_s"] == 30


def test_download_visibility_old_releases_and_unpublish(client):
    z1, z2 = package(), package("m2-pen-mouse", onnx=b"v2")
    publish(client, z1)
    publish(client, z2, key="pen-mouse", customers="custB")
    r = client.get("/api/updates/releases/pen-mouse/1/package", headers=A)
    assert r.status_code == 200 and r.content == z1 and r.headers["x-package-sha256"] == hashlib.sha256(z1).hexdigest()
    assert client.get("/api/updates/releases/pen-mouse/2/package", headers=A).status_code == 404    # not visible to A
    assert client.get("/api/updates/releases/pen-mouse/2/package", headers=B).content == z2
    assert client.get("/api/updates/releases/pen-mouse/1/package", headers=B).content == z1       # older release (rollback)
    for path in ("/api/updates/releases/pen-mouse/9/package", "/api/updates/releases/PEN/1/package",
                 "/api/updates/releases/..%2Fx/1/package", "/api/updates/releases/pen-mouse/0/package"):
        assert client.get(path, headers=A).status_code == 404, path
    assert client.get("/api/updates/releases/pen-mouse/x/package", headers=A).status_code == 422
    # unpublish r2: B is offered r1 again as latest; the number 2 is never reused
    assert client.delete("/api/updates/releases/pen-mouse/2", headers=P).json() == {"deleted": {"key": "pen-mouse", "release": 2}}
    assert client.delete("/api/updates/releases/pen-mouse/2", headers=P).status_code == 404
    assert client.delete("/api/updates/releases/BAD/1", headers=P).status_code == 404
    assert client.get("/api/updates/releases/pen-mouse/2/package", headers=B).status_code == 404
    b = check(client, [{"key": "pen-mouse", "release": 2}], headers=B).json()
    assert b["models"] == [] and [r["release"] for r in b["releases"][0]["releases"]] == [1]
    assert publish(client, package("m3-pen-mouse", onnx=b"v3"), key="pen-mouse").json()["release"] == 3


def test_clients_recorded(client, settings):
    lst = client.get("/api/updates/clients", headers=P).json()["clients"]
    assert [(c["customer"], c["last_seen"], c["configured"]) for c in lst] == [("custA", None, True), ("custB", None, True)]
    check(client, [{"key": "pen-mouse", "release": 3, "model_id": "m1", "version": "v"}], version="V3")
    check(client, [{"key": "pen-mouse", "release": 2, "model_id": "m0", "version": "u"}], version="V3")
    c = client.get("/api/updates/clients", headers=P).json()["clients"][0]
    assert c["customer"] == "custA" and c["detector_version"] == "V3" and c["last_seen"].endswith("Z") and c["checks"] == 2
    assert c["installed"] == [{"key": "pen-mouse", "release": 2, "model_id": "m0", "version": "u"}] and c["ip"]
    assert sorted(os.listdir(settings.data / "clients")) == ["custA.json"]


def test_publish_accepts_v5_manifest_with_per_object_thresholds(client, settings):
    """Trainer V5 adds optional top-level 'thresholds' / 'threshold_info' to the manifest: stored and served byte-identical."""
    z = package("m20261215-120000-pen-mouse", thresholds={"pen": 0.52, "mouse": 0.31},
                threshold_info={"basis": "held_out_frames", "classes": {"pen": {"threshold": 0.52, "status": "ok"}}})
    r = publish(client, z)
    assert r.status_code == 201, r.text
    assert (settings.data / "releases" / "pen-mouse" / "1" / "package.zip").read_bytes() == z
