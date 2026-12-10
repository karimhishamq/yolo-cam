"""FastAPI server: input validation, HTTP endpoints, WebSocket protocol, model selection, Detect UI."""
import json

import pytest
from fastapi.testclient import TestClient

from app import server
from app.install_model import install
from app.server import Settings, create_app
from conftest import jpg, make_onnx, make_package


# ---------------- validation helpers (unchanged semantics) ----------------
def test_jpeg_size_reads_header():
    assert server.jpeg_size(jpg(320, 200)) == (320, 200)
    assert server.jpeg_size(jpg(17, 301)) == (17, 301)


def test_jpeg_size_rejects_garbage():
    assert server.jpeg_size(b"") is None
    assert server.jpeg_size(b"\x00\x01\x02\x03\x04") is None
    assert server.jpeg_size(b"\xff\xd8\xff") is None


def test_infer_rejects_bad_and_huge_without_model():
    assert server.infer(None, b"", 0.3) == {"error": "bad image"}
    assert server.infer(None, b"notajpeg", 0.3) == {"error": "bad image"}
    assert server.infer(None, jpg(5000, 10), 0.3) == {"error": "image too large"}
    assert server.infer(None, b"\xff\xd8" + b"\0" * (server.MAX_BYTES + 1), 0.3) == {"error": "image too large"}
    assert server.infer(None, jpg(64, 48), 0.3) == {"error": "model unavailable"}


def test_infer_never_raises():
    class Boom:
        def detect(self, *a):
            raise RuntimeError("x")
    assert server.infer(Boom(), jpg(64, 48), 0.3) == {"error": "inference failed"}


def test_parse_conf_rejects_non_finite_and_clamps():
    assert server.parse_conf(float("nan"), 0.4) == 0.4
    assert server.parse_conf(float("inf"), 0.4) == 0.4
    assert server.parse_conf(-float("inf"), 0.4) == 0.4
    assert server.parse_conf(json.loads('{"c": NaN}')["c"], 0.3) == 0.3
    assert server.parse_conf("abc", 0.4) == 0.4 and server.parse_conf(None, 0.4) == 0.4
    assert server.parse_conf(5, 0.4) == 0.99 and server.parse_conf(0, 0.4) == 0.01
    assert server.parse_conf("0.5", 0.4) == 0.5


def test_parse_exclude_and_per_model_exclude():
    assert server.parse_exclude([0, "5"], frozenset()) == {0, 5}
    assert server.parse_exclude(["x"], frozenset({1})) == {1}
    assert server.parse_exclude(list(range(200)), frozenset()) == set(range(80))
    assert server.parse_exclude(None, frozenset({2})) == {2}
    assert server.effective_exclude("fast", {0}) == {0}
    assert server.effective_exclude("accurate", {0, 5}) == {0, 5}
    assert server.effective_exclude("custom", {0}) == frozenset()
    assert server.effective_exclude("custom:m1", {0}) == frozenset()


# ---------------- app fixtures ----------------
@pytest.fixture
def env(tmp_path):
    """Built-in fast/accurate = tiny 640 ONNX (class 0 box, COCO names); data dir with an empty registry."""
    fast = make_onnx(tmp_path / "fast.onnx", size=640, names=None, cls=0)
    acc = make_onnx(tmp_path / "acc.onnx", size=640, names=None, cls=2)
    s = Settings(data=tmp_path / "data", builtin={"fast": str(fast), "accurate": str(acc)}, threads=1)
    return s, tmp_path


@pytest.fixture
def client(env):
    s, _ = env
    with TestClient(create_app(s)) as c:
        c.get("/api/detect/health")
        _wait_ready(c)
        yield c


def _wait_ready(c, n=200):
    import time
    for _ in range(n):
        if c.get("/api/detect/health").status_code == 200:
            return
        time.sleep(0.05)
    raise AssertionError("built-in models did not load")


def _install(env, mid, classes=("bottle", "cup"), cls=0, **kw):
    s, tmp = env
    names = "{" + ", ".join(f"{i}: '{c}'" for i, c in enumerate(classes)) + "}"
    p = make_package(tmp / f"{mid}.zip", tmp, id=mid, classes=list(classes), onnx_kw={"names": names, "cls": cls}, **kw)
    return install(p, root=s.data / "models")


# ---------------- HTTP ----------------
def test_health_503_until_builtin_loaded_then_200(env):
    s, tmp = env
    s.builtin = {"fast": str(tmp / "missing.onnx"), "accurate": s.builtin["accurate"]}
    with TestClient(create_app(s)) as c:
        import time
        time.sleep(0.5)
        r = c.get("/api/detect/health")
        assert r.status_code == 503 and "error" in r.json()


def test_models_lists_builtin_and_installed_custom(client, env):
    r = client.get("/api/detect/models").json()
    assert [m["id"] for m in r["models"]] == ["fast", "accurate"] and r["default_custom"] is None
    assert r["models"][0]["kind"] == "coco" and len(r["models"][0]["classes"]) == 80 and r["models"][0]["imgsz"] == 640
    _install(env, "m1")
    _install(env, "m2", classes=("pen",), version="7")
    r = client.get("/api/detect/models").json()
    ids = [m["id"] for m in r["models"]]
    assert ids[:2] == ["fast", "accurate"] and set(ids[2:]) == {"custom:m1", "custom:m2"}
    m2 = [m for m in r["models"] if m["id"] == "custom:m2"][0]
    assert m2["kind"] == "custom" and m2["model_id"] == "m2" and m2["classes"] == ["pen"] and m2["version"] == "7"
    assert m2["imgsz"] == 480 and m2["installed"] and "dir" not in m2 and "sha256" not in m2
    assert r["default_custom"] == ids[2]                 # newest install
    info = client.get("/api/detect/info").json()
    assert info["ready"] is True and info["custom_models"] == 2 and info["service"] == "yolo-cam-detector"


def test_import_raw_and_multipart_then_delete(client, env):
    s, tmp = env
    z = make_package(tmp / "imp.zip", tmp, id="imp1").read_bytes()
    r = client.post("/api/detect/models/import", content=z, headers={"Content-Type": "application/zip"})
    assert r.status_code == 201 and r.json()["installed"]["id"] == "custom:imp1"
    assert "custom:imp1" in [m["id"] for m in client.get("/api/detect/models").json()["models"]]
    assert client.post("/api/detect/models/import", content=z).status_code == 409           # already installed
    z2 = make_package(tmp / "imp2.zip", tmp, id="imp2").read_bytes()
    r = client.post("/api/detect/models/import", files={"file": ("imp2.zip", z2, "application/zip")})
    assert r.status_code == 201 and r.json()["installed"]["model_id"] == "imp2"
    with client.websocket_connect("/api/detect/ws") as ws:                                   # usable right away
        ws.send_text(json.dumps({"type": "config", "model": "custom:imp2"}))
        assert _frame(ws, jpg(64, 48))["model_id"] == "imp2"
    assert client.delete("/api/detect/models/custom:imp1").json() == {"removed": "custom:imp1"}
    assert client.delete("/api/detect/models/imp2").status_code == 200
    assert client.delete("/api/detect/models/imp2").status_code == 404
    assert client.delete("/api/detect/models/fast").status_code == 400                       # built-ins stay
    assert [m["id"] for m in client.get("/api/detect/models").json()["models"]] == ["fast", "accurate"]
    assert not [p.name for p in (s.data / "models").iterdir()]                                # no upload/staging leftovers


def test_cross_site_requests_refused(client, env):
    """A page on another site must not import/remove models or drive the detector from the user's browser."""
    s, tmp = env
    z = make_package(tmp / "x.zip", tmp, id="xsite").read_bytes()
    evil = {"Origin": "https://evil.example"}
    for headers in (evil, {"Origin": "null"}):
        assert client.post("/api/detect/models/import", content=z, headers={**headers, "Content-Type": "text/plain"}).status_code == 403
        assert client.post("/api/detect/models/import", files={"file": ("x.zip", z, "application/zip")}, headers=headers).status_code == 403
    assert not [p.name for p in (s.data / "models").iterdir()] if (s.data / "models").exists() else True
    same = {"Origin": "http://testserver"}                                                  # the detector's own page
    assert client.post("/api/detect/models/import", content=z, headers=same).status_code == 201
    assert client.delete("/api/detect/models/xsite", headers=evil).status_code == 403
    assert client.delete("/api/detect/models/xsite", headers=same).status_code == 200
    from starlette.websockets import WebSocketDisconnect as _WSD
    with pytest.raises(_WSD):
        with client.websocket_connect("/api/detect/ws", headers=evil) as ws:
            ws.receive_text()
    with client.websocket_connect("/api/detect/ws", headers=same) as ws:
        assert _frame(ws, jpg(64, 48))["model"] == "fast"


def test_import_rejects_invalid_packages(client, env):
    s, tmp = env
    bad = [b"not a zip", make_package(tmp / "pt.zip", tmp, extra={"best.pt": b"x"}).read_bytes(),
           make_package(tmp / "tr.zip", tmp, extra={"../x": b"x"}).read_bytes(),
           make_package(tmp / "sz.zip", tmp, imgsz=640).read_bytes()]
    for z in bad:
        r = client.post("/api/detect/models/import", content=z)
        assert r.status_code == 422 and r.json()["error"], r.text
    assert client.post("/api/detect/models/import", content=b"").status_code == 400
    assert client.post("/api/detect/models/import", files={"other": ("a", b"x")}).status_code == 400
    assert len(client.get("/api/detect/models").json()["models"]) == 2
    assert not list((s.data / "models").iterdir())


def test_import_size_limit(env):
    s, tmp = env
    s.max_import_mb = 1
    with TestClient(create_app(s)) as c:
        r = c.post("/api/detect/models/import", content=b"x" * (3 << 20))
        assert r.status_code == 413 and "error" in r.json()


def test_import_disabled_by_flag(env, monkeypatch):
    s, tmp = env
    monkeypatch.setenv("DETECTOR_ALLOW_IMPORT", "0")
    assert Settings.from_env().allow_import is False
    monkeypatch.setenv("DETECTOR_ALLOW_IMPORT", "1")
    assert Settings.from_env().allow_import is True
    s.allow_import = False
    with TestClient(create_app(s)) as c:
        z = make_package(tmp / "f.zip", tmp).read_bytes()
        r = c.post("/api/detect/models/import", content=z)
        assert r.status_code == 403 and "disabled" in r.json()["error"]
        assert c.delete("/api/detect/models/custom:x").status_code == 403
        assert c.get("/api/detect/models").json()["allow_import"] is False   # the UI hides the button on this
        assert c.get("/api/detect/info").json()["allow_import"] is False


def test_ui_served_and_root_redirects(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/detect/"
    assert client.get("/detect", follow_redirects=False).headers["location"] == "/detect/"
    r = client.get("/detect/")
    assert r.status_code == 200 and "app.js" in r.text and r.headers["cache-control"] == "no-cache"
    assert "tabTrain" not in r.text and "train.js" not in r.text and "YC" not in r.text
    assert client.get("/detect/app.js").status_code == 200
    assert client.get("/detect/../app/server.py").status_code == 404


# ---------------- WebSocket ----------------
def _frame(ws, data):
    ws.send_bytes(data)
    return json.loads(ws.receive_text())


def test_ws_builtin_protocol_and_exclude(client):
    with client.websocket_connect("/api/detect/ws") as ws:
        r = _frame(ws, jpg(640, 480))                      # default: fast, conf 0.35
        assert r["model"] == "fast" and r["w"] == 640 and r["h"] == 480 and isinstance(r["ms"], float)
        d = r["dets"][0]
        assert d["name"] == "person" and d["cls"] == 0 and set(d) == {"x1", "y1", "x2", "y2", "conf", "cls", "name", "poly"} and d["poly"]
        ws.send_text(json.dumps({"type": "config", "model": "fast", "conf": 0.35, "exclude": [0]}))
        assert _frame(ws, jpg(640, 480))["dets"] == []     # persons hidden server-side
        ws.send_text(json.dumps({"type": "config", "model": "accurate"}))
        r = _frame(ws, jpg(640, 480))
        assert r["model"] == "accurate" and r["dets"][0]["name"] == "car"
        ws.send_text(json.dumps({"type": "config", "conf": 0.95}))
        assert _frame(ws, jpg(640, 480))["dets"] == []     # conf above the box score
        ws.send_text("not json")
        ws.send_text(json.dumps({"type": "config", "model": "../../etc", "conf": "nan"}))
        assert _frame(ws, jpg(64, 48))["model"] == "accurate"
        assert _frame(ws, b"garbage") == {"error": "bad image"}
        assert _frame(ws, jpg(5000, 10)) == {"error": "image too large"}


def test_ws_custom_selection_by_id_and_alias(client, env):
    _install(env, "m1", classes=("bottle", "cup"), cls=1)
    with client.websocket_connect("/api/detect/ws") as ws:
        ws.send_text(json.dumps({"type": "config", "model": "custom:m1", "conf": 0.3, "exclude": [0]}))
        r = _frame(ws, jpg(640, 480))
        assert r["model"] == "custom" and r["model_id"] == "m1" and r["classes"] == 2
        assert [d["name"] for d in r["dets"]] == ["cup"] and r["dets"][0]["poly"]   # COCO exclude [0] ignored for custom
        ws.send_text(json.dumps({"type": "config", "model": "custom:nope"}))
        assert _frame(ws, jpg(64, 48))["error"] == "custom model unavailable"
        ws.send_text(json.dumps({"type": "config", "model": "custom"}))           # alias = newest install
        assert _frame(ws, jpg(64, 48))["model_id"] == "m1"
        ws.send_text(json.dumps({"type": "config", "model": "fast"}))
        assert _frame(ws, jpg(64, 48))["model"] == "fast"
    _install(env, "m2", classes=("pen",))
    with client.websocket_connect("/api/detect/ws") as ws:
        ws.send_text(json.dumps({"type": "config", "model": "custom"}))
        r = _frame(ws, jpg(64, 48))
        assert r["model_id"] == "m2" and r["dets"][0]["name"] == "pen"


def test_ws_custom_unavailable_when_nothing_installed(client):
    with client.websocket_connect("/api/detect/ws") as ws:
        ws.send_text(json.dumps({"type": "config", "model": "custom"}))
        assert _frame(ws, jpg(64, 48))["error"] == "custom model unavailable"
