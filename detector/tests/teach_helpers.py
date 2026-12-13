"""Shared fixtures for the teaching tests: a detector app with teaching enabled (fake update server URL/key), a fake
builtin-model loader (no ONNX inference needed) and helpers that write a labelled object straight into the store."""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from imgs import ellipse_poly, frame, jpeg
from app.server import Settings, create_app
from app.teach import geom
from app.teach.util import write_json_atomic

URL = "http://updates.test"
KEY = "k" * 24
P = "/api/detect/teach"
HERE = Path(__file__).parent
FAKE_WORKER = str(HERE / "fake_teach_worker.py")
FAKE_SAM = str(HERE / "fake_sam.py")


def settings(tmp_path, url=URL, key=KEY, **kw):
    return Settings(data=tmp_path / "data", builtin={"fast": "fast.onnx", "accurate": "acc.onnx"}, threads=1,
                    update_url=url, update_key=key, update_start_delay_s=3600, weights=tmp_path / "w", teach_threads=1, **kw)


def make_app(tmp_path, fake_worker=False, transport=None, **kw):
    s = settings(tmp_path, **kw)
    wc = (lambda j: [sys.executable, FAKE_WORKER, j["type"], j["dir"]]) if fake_worker else None
    return create_app(s, loader=lambda p, n, t: object(), update_transport=transport, teach_worker_cmd=wc,
                      teach_sam_cmd=[sys.executable, FAKE_SAM])


def client(app):
    return TestClient(app)


def labelled_object(store, name="pen", n=8, val=True, statuses=None):
    """Object with train (+ val) sessions: selected frames + labels. statuses: {i: (status, flags)} overrides."""
    o = store.create_object(name)
    sids = {}
    for role in ("train", "val") if val else ("train",):
        sid = store.create_session(o["id"], role)["id"]
        sd = store.sdir(o["id"], sid)
        (sd / "selected").mkdir()
        (sd / "labels").mkdir()
        (sd / "thumbs").mkdir()
        idx = []
        for i in range(n):
            fid = f"{i:06d}"
            cx = 60 + int(200 * i / n)
            img = frame(i + (50 if role == "val" else 0), obj=(cx, 120), ax=35, ay=55)
            (sd / "selected" / f"{fid}.jpg").write_bytes(jpeg(img))
            (sd / "thumbs" / f"{fid}.jpg").write_bytes(jpeg(img[::2, ::2]))
            idx.append({"fid": fid, "t_client_ms": i * 200, "w": 320, "h": 240})
            poly = ellipse_poly(cx, 120, 35, 55)
            st, fl = (statuses or {}).get(i, ("auto", []))
            write_json_atomic(sd / "labels" / f"{fid}.json", {"fid": fid, "polygon": poly, "bbox": geom.poly_bbox(poly),
                                                               "area": geom.poly_area(poly), "status": st, "flags": fl,
                                                               "seed": i == 0, "score": 0.9, "w": 320, "h": 240})
        write_json_atomic(sd / "selected" / "index.json", idx)
        j = store.session(o["id"], sid)
        j.update(state="finished", frames=n)
        write_json_atomic(sd / "session.json", j)
        sids[role] = sid
    return o["id"], sids
