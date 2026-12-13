"""Customer submissions: upload (client key) -> validation -> storage; publisher list / download / delete; auth; limits."""
import hashlib
import io
import json
import os
import sys
import uuid
import zipfile

os.environ.setdefault("UPDATE_NO_AUTOAPP", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from fastapi.testclient import TestClient

from app.server import Settings, create_app, parse_client_keys

PUB = "pub-" + "p" * 20
KA, KB = "key-a-" + "a" * 20, "key-b-" + "b" * 20
P = {"Authorization": "Bearer " + PUB}
A = {"Authorization": "Bearer " + KA}
B = {"Authorization": "Bearer " + KB}
JPG = b"\xff\xd8\xff\xe0" + b"\x00" * 200
U = "/api/updates/submissions"


def label(fid, w=320, h=240, **kw):
    lab = {"fid": fid, "polygon": [[10, 10], [100, 10], [100, 90], [10, 90]], "bbox": [10, 10, 100, 90], "area": 7200.0,
           "status": "auto", "flags": [], "w": w, "h": h, "seed": fid == "000000", "score": 0.9}
    lab.update(kw)
    return lab


def make_zip(sid=None, n_train=3, n_val=2, mutate=None, extra=(), sub_over=None, raw_sub=None):
    """Valid submission zip; mutate(members dict name->bytes) may break it."""
    sid = sid or str(uuid.uuid4())
    members, sessions = {}, []
    for role, n in (("train", n_train), ("val", n_val)):
        fr = []
        for i in range(n):
            fid = f"{i:06d}"
            members[f"{role}/frames/{fid}.jpg"] = JPG
            members[f"{role}/labels/{fid}.json"] = json.dumps(label(fid)).encode()
            fr.append({"fid": fid, "w": 320, "h": 240})
        if n or role == "train":
            sessions.append({"role": role, "frames": fr})
    sub = {"schema_version": 1, "submission_id": sid, "object": {"name": "Pen", "class_name": "pen"}, "detector_version": "1.1.0",
           "created": "2026-12-13T10:00:00Z", "sessions": sessions, "counts": {"train": n_train, "val": n_val, "frames": n_train + n_val}}
    sub.update(sub_over or {})
    members["submission.json"] = raw_sub if raw_sub is not None else json.dumps(sub).encode()
    if mutate:
        mutate(members)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in members.items():
            z.writestr(k, v)
        for k, v in extra:
            z.writestr(k, v)
    return buf.getvalue(), sid


@pytest.fixture
def settings(tmp_path):
    return Settings(data=tmp_path / "data", publish_key=PUB, client_keys=parse_client_keys(f"custA:{KA},custB:{KB}"))


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c


def post(c, data, headers=A, ctype="application/zip"):
    return c.post(U, content=data, headers={**headers, "Content-Type": ctype})


def test_happy_path_list_download_delete(client, settings):
    data, sid = make_zip()
    r = post(client, data)
    assert r.status_code == 201, r.text
    j = r.json()
    assert j["submission_id"] == sid and j["sha256"] == hashlib.sha256(data).hexdigest() and j["bytes"] == len(data)
    assert j["customer"] == "custA" and j["received"]
    d = settings.data / "submissions" / "custA" / sid
    assert (d / "submission.zip").read_bytes() == data
    meta = json.loads((d / "meta.json").read_text())
    assert meta["object"] == {"name": "Pen", "class_name": "pen"} and meta["counts"] == {"train": 3, "val": 2, "frames": 5}
    assert meta["fetched"] is None and meta["downloads"] == 0
    lst = client.get(U, headers=P).json()["submissions"]
    assert [m["submission_id"] for m in lst] == [sid] and lst[0]["customer"] == "custA"
    assert client.get("/api/updates/health").json()["submissions"] == 1
    g = client.get(f"{U}/custA/{sid}/package", headers=P)
    assert g.status_code == 200 and g.content == data and g.headers["x-submission-sha256"] == j["sha256"]
    m2 = client.get(U, headers=P).json()["submissions"][0]
    assert m2["fetched"] and m2["downloads"] == 1
    assert client.get(f"{U}/custB/{sid}/package", headers=P).status_code == 404          # wrong customer
    assert client.delete(f"{U}/custA/{sid}", headers=P).json() == {"deleted": {"customer": "custA", "submission_id": sid}}
    assert client.get(f"{U}/custA/{sid}/package", headers=P).status_code == 404
    assert client.delete(f"{U}/custA/{sid}", headers=P).status_code == 404
    assert client.get(U, headers=P).json()["submissions"] == []


def test_val_optional(client):
    data, _ = make_zip(n_val=0)
    assert post(client, data).status_code == 201


def test_duplicates(client):
    data, sid = make_zip()
    sha = post(client, data).json()["sha256"]
    r = post(client, data)
    assert r.status_code == 409 and r.json()["sha256"] == sha and r.json()["submission_id"] == sid
    r = post(client, data, headers=B)
    assert r.status_code == 409 and "sha256" not in r.json()
    assert len(client.get(U, headers=P).json()["submissions"]) == 1


def test_auth(client):
    data, sid = make_zip()
    assert client.post(U, content=data, headers={"Content-Type": "application/zip"}).status_code == 401
    assert post(client, data, headers=P).status_code == 401                               # publisher key cannot submit
    assert post(client, data).status_code == 201
    for h in (A, B, {}):
        assert client.get(U, headers=h).status_code == 401                                # clients cannot list
        assert client.get(f"{U}/custA/{sid}/package", headers=h).status_code == 401
        assert client.delete(f"{U}/custA/{sid}", headers=h).status_code == 401
    assert client.get(U, headers=P).json()["submissions"][0]["submission_id"] == sid      # still there


def test_unconfigured_roles_503(tmp_path):
    with TestClient(create_app(Settings(data=tmp_path / "d"))) as c:
        data, _ = make_zip()
        assert post(c, data).status_code == 503
        assert c.get(U, headers=P).status_code == 503


def _setlab(name_fid, **kw):
    def f(m):
        m[f"train/labels/{name_fid}.json"] = json.dumps({**label(name_fid), **kw}).encode()
    return f


BAD = {
    "zip-slip ../": dict(extra=[("../x", b"x")]),
    "absolute": dict(extra=[("/abs", b"x")]),
    "nested slip": dict(extra=[("train/frames/../../x.jpg", JPG)]),
    "extra member": dict(extra=[("notes.txt", b"hi")]),
    "directory entry": dict(extra=[("train/", b"")]),
    "missing label": dict(mutate=lambda m: m.pop("train/labels/000001.json")),
    "label fid mismatch": dict(mutate=_setlab("000001", fid="000002")),
    "bad label json": dict(mutate=lambda m: m.__setitem__("train/labels/000001.json", b"{nope")),
    "bad submission json": dict(raw_sub=b"{nope"),
    "schema version": dict(sub_over={"schema_version": 2}),
    "bad uuid": dict(sid="NOT-A-UUID"),
    "jpeg magic": dict(mutate=lambda m: m.__setitem__("train/frames/000001.jpg", b"GIF89a" + b"0" * 100)),
    "auto too_large": dict(mutate=_setlab("000001", flags=["too_large"])),
    "two-point polygon": dict(mutate=_setlab("000001", polygon=[[1, 1], [5, 5]])),
    "rejected status": dict(mutate=_setlab("000001", status="rejected")),
    "point outside": dict(mutate=_setlab("000001", polygon=[[1, 1], [500, 5], [5, 50]])),
    "w mismatch": dict(mutate=_setlab("000001", w=640)),
    "counts mismatch": dict(sub_over={"counts": {"train": 9, "val": 2, "frames": 11}}),
    "no train frames": dict(n_train=0),
    "bad name": dict(sub_over={"object": {"name": "<script>", "class_name": "x"}}),
}


@pytest.mark.parametrize("case", list(BAD))
def test_invalid_submissions_422(client, settings, case):
    data, _ = make_zip(**BAD[case])
    r = post(client, data)
    assert r.status_code == 422, (case, r.text)
    assert "error" in r.json()
    assert not any((settings.data / "submissions").glob("*/*")) if (settings.data / "submissions").exists() else True
    assert not list((settings.data / ".tmp").iterdir())                                   # temp upload cleaned up


def test_not_a_zip_empty_type_and_size(client, tmp_path):
    assert post(client, b"PK\x03\x04garbage" * 10).status_code == 422
    assert post(client, b"").status_code == 400
    data, _ = make_zip()
    assert post(client, data, ctype="multipart/form-data; boundary=x").status_code == 415
    s = Settings(data=tmp_path / "small", publish_key=PUB, client_keys=parse_client_keys(f"custA:{KA}"), max_submission_mb=1)
    with TestClient(create_app(s)) as c:
        r = post(c, b"\x00" * ((1 << 20) + 10))
        assert r.status_code == 413
        assert post(c, data).status_code == 201


def test_content_length_required(client):
    data, _ = make_zip()

    def gen():
        yield data
    r = client.post(U, content=gen(), headers={**A, "Content-Type": "application/zip"})   # chunked: no Content-Length
    assert r.status_code == 411


def test_bad_ids_404(client):
    data, sid = make_zip()
    post(client, data)
    for cust, s in (("custA", "..%2Fx"), ("..", sid), ("custA", "%2e%2e"), ("custA", sid.upper()), ("custA", "x" * 36), ("cu%2Fst", sid)):
        assert client.get(f"{U}/{cust}/{s}/package", headers=P).status_code == 404, (cust, s)
        assert client.delete(f"{U}/{cust}/{s}", headers=P).status_code == 404, (cust, s)
