"""Software packages on the update server: publish (structure, optional signature check, 409 duplicate), list,
unpublish, auth, visibility in the check reply and the package download, client check-in fields; trainer packages
(company-internal, publisher key only, never offered to or downloadable by customers); old storage layout migration."""
import base64
import hashlib
import io
import json
import os
import sys
import zipfile

os.environ.setdefault("UPDATE_NO_AUTOAPP", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from fastapi.testclient import TestClient

from app.server import Settings, create_app, parse_client_keys

PUB = "pub-" + "p" * 20
KA, KB = "key-a-" + "a" * 20, "key-b-" + "b" * 20
P = {"Authorization": "Bearer " + PUB}
A = {"Authorization": "Bearer " + KA}
B = {"Authorization": "Bearer " + KB}
BASE = "py3.11-test-1"
KEY = Ed25519PrivateKey.generate()
KEY_B64 = base64.b64encode(KEY.public_key().public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw)).decode()


def swpkg(version="V3", base=BASE, key=KEY, files=None, extra=None, skip=(), man=None, init_version=None, kind="detector"):
    const, entry = ("TRAINER_VERSION", "app/main.py") if kind == "trainer" else ("DETECTOR_VERSION", "app/server.py")
    files = files or {"app/__init__.py": f'{const} = "{init_version or version}"\n'.encode(), entry: b"app = None\n",
                      "web/index.html": b"<html></html>"}
    m = man or {"schema_version": 1, "kind": kind, "version": version, "requires_base": base, "created": "2026-12-14T10:00:00Z",
                "notes": "from manifest", "files": {p: hashlib.sha256(d).hexdigest() for p, d in files.items()}}
    mb = json.dumps(m, indent=1, sort_keys=True).encode()
    sig = base64.b64encode(key.sign(mb))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for n, d in [("manifest.json", mb), ("signature", sig)] + list(files.items()) + list((extra or {}).items()):
            if n not in skip:
                z.writestr(n, d)
    return buf.getvalue()


@pytest.fixture
def settings(tmp_path):
    return Settings(data=tmp_path / "data", publish_key=PUB, client_keys=parse_client_keys(f"custA:{KA},custB:{KB}"))


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def publish(c, data, headers=P, **params):
    return c.post("/api/updates/software", params=params, content=data, headers={**headers, "Content-Type": "application/zip"})


def check(c, headers=A, **extra):
    return c.post("/api/updates/check", json={"detector_version": "V2", "installed": [], **extra}, headers=headers)


def test_publish_list_duplicate_and_unpublish(client, settings):
    data = swpkg("V3")
    r = publish(client, data, notes="Bug fixes")
    assert r.status_code == 201, r.text
    rel = r.json()
    assert rel["version"] == "V3" and rel["requires_base"] == BASE and rel["notes"] == "Bug fixes" and rel["customers"] == []
    assert rel["package_sha256"] == hashlib.sha256(data).hexdigest() and rel["package_bytes"] == len(data) and rel["files"] == 3
    assert rel["signature_verified"] is False and rel["warnings"] == []
    assert sorted(os.listdir(settings.data / "software" / "detector" / "V3")) == ["package.zip", "release.json"]
    assert rel["kind"] == "detector"
    r = publish(client, swpkg("V3"))
    assert r.status_code == 409 and "already published" in r.json()["error"]
    assert publish(client, swpkg("V10")).json()["notes"] == "from manifest"           # default notes from the manifest
    lst = client.get("/api/updates/software", headers=P).json()
    assert [v["version"] for v in lst["versions"]] == ["V10", "V3"] and lst["signature_check"] is False
    assert client.delete("/api/updates/software/V3", headers=P).json() == {"deleted": {"version": "V3"}}
    assert client.delete("/api/updates/software/V3", headers=P).status_code == 404
    assert client.delete("/api/updates/software/..", headers=P).status_code == 404
    assert [v["version"] for v in client.get("/api/updates/software", headers=P).json()["versions"]] == ["V10"]
    assert not [p for p in os.listdir(settings.data / "software" / "detector") if p.startswith(".tmp-")]      # (.del-* removal may lag on Windows: AV)


@pytest.mark.parametrize("data,needle", [
    (b"not a zip", "not a valid zip"),
    (swpkg(skip=("signature",)), "no signature"),
    (swpkg(extra={"app/evil.py": b"x"}), "do not match"),
    (swpkg(extra={"../evil.py": b"x"}), "unsafe"),
    (swpkg(extra={"Dockerfile": b"x"}), "unexpected"),
    (swpkg(skip=("web/index.html",)), "do not match"),
    (swpkg(version="1.3.0"), "V<n>"),                    # legacy semver name: refused
    (swpkg(version="v3"), "V<n>"),
    (swpkg(version="V03"), "V<n>"),
    (swpkg(version="V10000"), "V<n>"),
    (swpkg(init_version="V29"), "DETECTOR_VERSION"),
    (swpkg(man={"schema_version": 2}), "schema_version"),
])
def test_publish_rejects_bad_packages(client, data, needle):
    r = publish(client, data)
    assert r.status_code == 422 and needle in r.json()["error"], r.text


def test_publish_rejects_tampered_file(client):
    files = {"app/__init__.py": b'DETECTOR_VERSION = "V3"\n', "app/server.py": b"app = None\n", "web/index.html": b"x"}
    m = {"schema_version": 1, "kind": "detector", "version": "V3", "requires_base": BASE,
         "files": {p: hashlib.sha256(d).hexdigest() for p, d in files.items()}}
    files["app/server.py"] = b"evil = 1\n"
    r = publish(client, swpkg(files=files, man=m))
    assert r.status_code == 422 and "sha256 of app/server.py" in r.json()["error"]


def test_publish_http_errors(client, settings):
    assert publish(client, swpkg(), headers=A).status_code == 401
    assert publish(client, swpkg(), headers={}).status_code == 401
    assert client.post("/api/updates/software", content=swpkg(), headers={**P, "Content-Type": "text/plain"}).status_code == 415
    assert publish(client, b"").status_code == 400
    assert publish(client, swpkg(), customers="bad id!").status_code == 422
    assert publish(client, swpkg(), notes="x" * 501).status_code == 422
    settings.max_software_mb = 0
    assert publish(client, swpkg()).status_code == 413
    assert client.get("/api/updates/software", headers=A).status_code == 401


def test_signature_verified_when_public_key_configured(tmp_path):
    s = Settings(data=tmp_path / "d", publish_key=PUB, client_keys=parse_client_keys(f"custA:{KA}"), software_pubkey=KEY_B64)
    with TestClient(create_app(s)) as c:
        r = publish(c, swpkg(key=Ed25519PrivateKey.generate()))
        assert r.status_code == 422 and "signature" in r.json()["error"]
        r = publish(c, swpkg())
        assert r.status_code == 201 and r.json()["signature_verified"] is True
        assert c.get("/api/updates/software", headers=P).json()["signature_check"] is True
    with pytest.raises(ValueError):
        create_app(Settings(data=tmp_path / "e", software_pubkey="AAAA"))


def test_check_offers_visible_versions_and_download(client, settings):
    d13, d14 = swpkg("V3"), swpkg("V4", base="other-base")
    publish(client, d13, notes="for all")
    publish(client, d14, customers="custB", notes="B only")
    a = check(client, detector_base=BASE, software_running="builtin").json()["software"]
    assert a["current"] == "V2" and a["base"] == BASE
    assert a["available"] == [{"version": "V3", "requires_base": BASE, "notes": "for all", "published": a["available"][0]["published"],
                               "package_sha256": hashlib.sha256(d13).hexdigest(), "package_bytes": len(d13)}]
    b = check(client, headers=B).json()["software"]
    assert [v["version"] for v in b["available"]] == ["V4", "V3"] and b["available"][0]["requires_base"] == "other-base"
    r = client.get("/api/updates/software/V3/package", headers=A)
    assert r.status_code == 200 and r.content == d13 and r.headers["x-package-sha256"] == hashlib.sha256(d13).hexdigest()
    assert client.get("/api/updates/software/V4/package", headers=A).status_code == 404      # not visible to A
    assert client.get("/api/updates/software/V4/package", headers=B).content == d14
    assert client.get("/api/updates/software/V3/package", headers=P).status_code == 401
    assert client.get("/api/updates/software/V99/package", headers=A).status_code == 404
    client.delete("/api/updates/software/V3", headers=P)
    assert check(client).json()["software"]["available"] == []
    assert client.get("/api/updates/software/V3/package", headers=A).status_code == 404
    # check-in records base + running version
    c = client.get("/api/updates/clients", headers=P).json()["clients"][0]
    assert c["customer"] == "custA" and c["detector_version"] == "V2"


def test_checkin_records_software_fields(client):
    check(client, detector_base=BASE, software_running="V3")
    c = client.get("/api/updates/clients", headers=P).json()["clients"][0]
    assert c["detector_base"] == BASE and c["software_running"] == "V3"
    check(client, detector_base=5, software_running=["x"])
    c = client.get("/api/updates/clients", headers=P).json()["clients"][0]
    assert c["detector_base"] is None and c["software_running"] is None


def test_version_names_and_legacy_directories(client, settings):
    from app.software import VERSION_RE, version_key
    assert all(VERSION_RE.match(v) for v in ("V1", "V2", "V10", "V9999"))
    assert not any(VERSION_RE.match(v) for v in ("v1", "V0", "V01", "V1.2", "1.2.0", "V10000", "V1\n", "V\u0661", ""))
    assert version_key("V10") > version_key("V9") > version_key("1.2.0") == version_key("junk") == (-1,)
    assert publish(client, swpkg("V9")).status_code == 201 and publish(client, swpkg("V10")).status_code == 201
    legacy = settings.data / "software" / "detector" / "1.2.1"        # published under the old x.y.z scheme
    legacy.mkdir()
    (legacy / "package.zip").write_bytes(b"x")
    (legacy / "release.json").write_text(json.dumps({"version": "1.2.1", "requires_base": BASE, "customers": []}))
    assert [v["version"] for v in client.get("/api/updates/software", headers=P).json()["versions"]] == ["V10", "V9"]
    assert [a["version"] for a in check(client).json()["software"]["available"]] == ["V10", "V9"]
    assert client.get("/api/updates/software/1.2.1/package", headers=A).status_code == 404
    assert client.delete("/api/updates/software/1.2.1", headers=P).status_code == 404 and legacy.is_dir()


def tpkg(version="V3", **kw):
    return swpkg(version, kind="trainer", **kw)


def test_trainer_packages_are_publisher_only(client, settings):
    """Trainer versions: published with the publisher key next to detector versions (own directory, same version names do
    not collide), listed / downloaded / unpublished ONLY with the publisher key, never in a customer's check reply and
    never downloadable with a client key."""
    t3, d3 = tpkg("V3"), swpkg("V3")
    r = publish(client, t3, notes="Trainer fixes")
    assert r.status_code == 201, r.text
    assert r.json()["kind"] == "trainer" and r.json()["version"] == "V3" and r.json()["customers"] == []
    assert sorted(os.listdir(settings.data / "software" / "trainer" / "V3")) == ["package.zip", "release.json"]
    assert publish(client, tpkg("V3")).status_code == 409                               # duplicate within the kind
    assert publish(client, d3).status_code == 201                                       # detector V3: other kind, no clash
    assert publish(client, tpkg("V4"), customers="custA").status_code == 422           # no customers for trainer versions
    # lists are separate
    assert [v["version"] for v in client.get("/api/updates/software", headers=P).json()["versions"]] == ["V3"]
    assert [v["kind"] for v in client.get("/api/updates/software", headers=P).json()["versions"]] == ["detector"]
    tl = client.get("/api/updates/trainer-software", headers=P).json()
    assert [(v["kind"], v["version"], v["notes"]) for v in tl["versions"]] == [("trainer", "V3", "Trainer fixes")]
    # customers never see or get trainer versions
    sw = check(client).json()["software"]
    assert [a["version"] for a in sw["available"]] == ["V3"]
    assert client.get("/api/updates/software/V3/package", headers=A).content == d3        # the DETECTOR package
    for h in (A, B, {}):
        assert client.get("/api/updates/trainer-software", headers=h).status_code == 401
        assert client.get("/api/updates/trainer-software/V3/package", headers=h).status_code == 401
        assert client.delete("/api/updates/trainer-software/V3", headers=h).status_code == 401
    r = client.get("/api/updates/trainer-software/V3/package", headers=P)
    assert r.status_code == 200 and r.content == t3 and r.headers["x-package-sha256"] == hashlib.sha256(t3).hexdigest()
    assert client.get("/api/updates/trainer-software/V9/package", headers=P).status_code == 404
    assert client.get("/api/updates/trainer-software/..%2Fx/package", headers=P).status_code == 404
    # unpublishing one kind leaves the other alone
    assert client.delete("/api/updates/trainer-software/V3", headers=P).json() == {"deleted": {"kind": "trainer", "version": "V3"}}
    assert client.get("/api/updates/trainer-software", headers=P).json()["versions"] == []
    assert [v["version"] for v in client.get("/api/updates/software", headers=P).json()["versions"]] == ["V3"]
    assert client.delete("/api/updates/software/V3", headers=P).status_code == 200
    assert client.delete("/api/updates/trainer-software/V3", headers=P).status_code == 404


@pytest.mark.parametrize("data,needle", [
    (tpkg(init_version="V29"), "TRAINER_VERSION"),
    (tpkg(files={"app/__init__.py": b'TRAINER_VERSION = "V3"\n', "app/server.py": b"x", "web/index.html": b"x"}), "app/main.py"),
    (swpkg(files={"app/__init__.py": b'TRAINER_VERSION = "V3"\n', "app/server.py": b"x"}), "DETECTOR_VERSION"),
    (swpkg(kind="mystery"), "kind"),
])
def test_trainer_package_rules(client, data, needle):
    r = publish(client, data)
    assert r.status_code == 422 and needle in r.json()["error"], r.text


def test_trainer_routes_need_publishing_configured(tmp_path):
    s = Settings(data=tmp_path / "d", client_keys=parse_client_keys(f"custA:{KA}"))
    with TestClient(create_app(s)) as c:
        assert c.get("/api/updates/trainer-software", headers=A).status_code == 503
        assert c.get("/api/updates/trainer-software/V3/package", headers=A).status_code == 503


def test_old_layout_is_migrated(tmp_path):
    """software/<V<n>>/ (before trainer packages existed) is moved to software/detector/<V<n>>/ at startup."""
    s = Settings(data=tmp_path / "d", publish_key=PUB, client_keys=parse_client_keys(f"custA:{KA}"))
    with TestClient(create_app(s)) as c:
        assert publish(c, swpkg("V5")).status_code == 201
    root = tmp_path / "d" / "software"
    os.rename(root / "detector" / "V5", root / "V5")
    (root / "1.2.0").mkdir()                                              # legacy names are left alone
    with TestClient(create_app(s)) as c:
        assert [v["version"] for v in c.get("/api/updates/software", headers=P).json()["versions"]] == ["V5"]
        assert c.get("/api/updates/software/V5/package", headers=A).status_code == 200
    assert (root / "detector" / "V5" / "package.zip").is_file() and not (root / "V5").exists() and (root / "1.2.0").is_dir()
