"""Detector software packages on the update server: publish (structure, optional signature check, 409 duplicate), list,
unpublish, auth, visibility in the check reply and the package download, client check-in fields."""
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


def swpkg(version="1.3.0", base=BASE, key=KEY, files=None, extra=None, skip=(), man=None, init_version=None):
    files = files or {"app/__init__.py": f'DETECTOR_VERSION = "{init_version or version}"\n'.encode(), "app/server.py": b"app = None\n",
                      "web/index.html": b"<html></html>"}
    m = man or {"schema_version": 1, "kind": "detector", "version": version, "requires_base": base, "created": "2026-12-14T10:00:00Z",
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
    return c.post("/api/updates/check", json={"detector_version": "1.2.0", "installed": [], **extra}, headers=headers)


def test_publish_list_duplicate_and_unpublish(client, settings):
    data = swpkg("1.3.0")
    r = publish(client, data, notes="Bug fixes")
    assert r.status_code == 201, r.text
    rel = r.json()
    assert rel["version"] == "1.3.0" and rel["requires_base"] == BASE and rel["notes"] == "Bug fixes" and rel["customers"] == []
    assert rel["package_sha256"] == hashlib.sha256(data).hexdigest() and rel["package_bytes"] == len(data) and rel["files"] == 3
    assert rel["signature_verified"] is False and rel["warnings"] == []
    assert sorted(os.listdir(settings.data / "software" / "1.3.0")) == ["package.zip", "release.json"]
    r = publish(client, swpkg("1.3.0"))
    assert r.status_code == 409 and "already published" in r.json()["error"]
    assert publish(client, swpkg("1.10.0")).json()["notes"] == "from manifest"           # default notes from the manifest
    lst = client.get("/api/updates/software", headers=P).json()
    assert [v["version"] for v in lst["versions"]] == ["1.10.0", "1.3.0"] and lst["signature_check"] is False
    assert client.delete("/api/updates/software/1.3.0", headers=P).json() == {"deleted": {"version": "1.3.0"}}
    assert client.delete("/api/updates/software/1.3.0", headers=P).status_code == 404
    assert client.delete("/api/updates/software/..", headers=P).status_code == 404
    assert [v["version"] for v in client.get("/api/updates/software", headers=P).json()["versions"]] == ["1.10.0"]
    assert not [p for p in os.listdir(settings.data / "software") if p.startswith(".tmp-")]      # (.del-* removal may lag on Windows: AV)


@pytest.mark.parametrize("data,needle", [
    (b"not a zip", "not a valid zip"),
    (swpkg(skip=("signature",)), "no signature"),
    (swpkg(extra={"app/evil.py": b"x"}), "do not match"),
    (swpkg(extra={"../evil.py": b"x"}), "unsafe"),
    (swpkg(extra={"Dockerfile": b"x"}), "unexpected"),
    (swpkg(skip=("web/index.html",)), "do not match"),
    (swpkg(version="1.3"), "x.y.z"),
    (swpkg(init_version="1.2.9"), "DETECTOR_VERSION"),
    (swpkg(man={"schema_version": 2}), "schema_version"),
])
def test_publish_rejects_bad_packages(client, data, needle):
    r = publish(client, data)
    assert r.status_code == 422 and needle in r.json()["error"], r.text


def test_publish_rejects_tampered_file(client):
    files = {"app/__init__.py": b'DETECTOR_VERSION = "1.3.0"\n', "app/server.py": b"app = None\n", "web/index.html": b"x"}
    m = {"schema_version": 1, "kind": "detector", "version": "1.3.0", "requires_base": BASE,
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
    d13, d14 = swpkg("1.3.0"), swpkg("1.4.0", base="other-base")
    publish(client, d13, notes="for all")
    publish(client, d14, customers="custB", notes="B only")
    a = check(client, detector_base=BASE, software_running="builtin").json()["software"]
    assert a["current"] == "1.2.0" and a["base"] == BASE
    assert a["available"] == [{"version": "1.3.0", "requires_base": BASE, "notes": "for all", "published": a["available"][0]["published"],
                               "package_sha256": hashlib.sha256(d13).hexdigest(), "package_bytes": len(d13)}]
    b = check(client, headers=B).json()["software"]
    assert [v["version"] for v in b["available"]] == ["1.4.0", "1.3.0"] and b["available"][0]["requires_base"] == "other-base"
    r = client.get("/api/updates/software/1.3.0/package", headers=A)
    assert r.status_code == 200 and r.content == d13 and r.headers["x-package-sha256"] == hashlib.sha256(d13).hexdigest()
    assert client.get("/api/updates/software/1.4.0/package", headers=A).status_code == 404      # not visible to A
    assert client.get("/api/updates/software/1.4.0/package", headers=B).content == d14
    assert client.get("/api/updates/software/1.3.0/package", headers=P).status_code == 401
    assert client.get("/api/updates/software/9.9.9/package", headers=A).status_code == 404
    client.delete("/api/updates/software/1.3.0", headers=P)
    assert check(client).json()["software"]["available"] == []
    assert client.get("/api/updates/software/1.3.0/package", headers=A).status_code == 404
    # check-in records base + running version
    c = client.get("/api/updates/clients", headers=P).json()["clients"][0]
    assert c["customer"] == "custA" and c["detector_version"] == "1.2.0"


def test_checkin_records_software_fields(client):
    check(client, detector_base=BASE, software_running="1.3.0")
    c = client.get("/api/updates/clients", headers=P).json()["clients"][0]
    assert c["detector_base"] == BASE and c["software_running"] == "1.3.0"
    check(client, detector_base=5, software_running=["x"])
    c = client.get("/api/updates/clients", headers=P).json()["clients"][0]
    assert c["detector_base"] is None and c["software_running"] is None
