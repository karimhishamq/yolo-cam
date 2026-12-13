"""Teach a new object: REST API (objects, sessions, frames, select job, SAM seed via a fake SAM worker, propagate job,
labels), limits, path validation, busy handling, cross-site protection, gating without an update server, and that the
detection path never imports torch."""
import os
import sys
import time

import pytest

from imgs import frame, jpeg
from teach_helpers import P, client, make_app


@pytest.fixture
def c(tmp_path):
    app = make_app(tmp_path, sam_idle_s=1.0)
    with client(app) as cl:
        yield cl


@pytest.fixture
def cf(tmp_path):
    with client(make_app(tmp_path, fake_worker=True)) as cl:
        yield cl


def wait_job(c, jid, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = c.get(f"{P}/jobs/{jid}").json()
        if j["state"] in ("done", "failed", "cancelled", "interrupted"):
            return j
        time.sleep(0.2)
    raise AssertionError("job timeout")


def upload(c, oid, sid, n, batch=1, w=320, h=240):
    for i in range(0, n, batch):
        files = [("file", (f"f{k}.jpg", jpeg(frame(k, w, h, obj=(30 + (k * 7) % 250, 120))), "image/jpeg")) for k in range(i, min(n, i + batch))]
        r = c.post(f"{P}/objects/{oid}/sessions/{sid}/frames", files=files, data={"t": [str(k * 200) for k in range(i, min(n, i + batch))]})
        assert r.status_code == 201, r.text


def test_status_and_detection_path_stays_light(c):
    import app.server  # noqa: F401
    assert "torch" not in sys.modules and "ultralytics" not in sys.modules
    s = c.get(f"{P}/status").json()
    assert s["enabled"] is True and s["reason"] is None and s["limits"]["max_objects"] == 5 and s["sam"]["running"] is False
    assert c.get("/api/detect/info").json()["teach"] is True


def test_disabled_without_update_server(tmp_path):
    with client(make_app(tmp_path, url="")) as c:
        s = c.get(f"{P}/status").json()
        assert s["enabled"] is False and "UPDATE_SERVER_URL" in s["reason"]
        r = c.post(f"{P}/objects", json={"name": "pen"})
        assert r.status_code == 503 and "update server" in r.json()["error"]
        assert c.get(f"{P}/objects").status_code == 503
        assert c.get("/api/detect/info").json()["teach"] is False
    with client(make_app(tmp_path / "b", key="")) as c:
        assert "UPDATE_CLIENT_KEY" in c.get(f"{P}/status").json()["reason"]
    with client(make_app(tmp_path / "c", teach=False)) as c:
        assert "DETECTOR_TEACH" in c.get(f"{P}/status").json()["reason"]


def test_cross_site_requests_refused(c):
    evil = {"Origin": "https://evil.example"}
    assert c.post(f"{P}/objects", json={"name": "x"}, headers=evil).status_code == 403
    assert c.post(f"{P}/objects", content="name=x", headers={**evil, "Content-Type": "text/plain"}).status_code == 403
    oid = c.post(f"{P}/objects", json={"name": "x"}).json()["id"]
    for r in (c.delete(f"{P}/objects/{oid}", headers=evil), c.patch(f"{P}/objects/{oid}", json={"name": "y"}, headers=evil),
              c.post(f"{P}/objects/{oid}/send", headers=evil), c.post(f"{P}/sam/stop", headers={"Origin": "null"})):
        assert r.status_code == 403 and r.json() == {"error": "cross-site request refused"}
    assert c.get(f"{P}/objects", headers=evil).status_code == 200
    assert c.post(f"{P}/objects", json={"name": "z"}, headers={"Origin": "http://testserver"}).status_code == 201


def test_object_crud_and_limits(c):
    r = c.post(f"{P}/objects", json={"name": "Bottle"})
    assert r.status_code == 201 and r.json()["sessions"] == [] and r.json()["class_name"] == "Bottle"
    oid = r.json()["id"]
    assert c.post(f"{P}/objects", json={"name": "bottle"}).status_code == 409
    for bad in ("", "x" * 41, "a/b", "a\nb", "<script>"):
        assert c.post(f"{P}/objects", json={"name": bad}).status_code == 422, bad
    assert c.patch(f"{P}/objects/{oid}", json={"name": "Water bottle"}).json()["class_name"] == "Water bottle"
    for i in range(4):
        assert c.post(f"{P}/objects", json={"name": f"o{i}"}).status_code == 201
    assert c.post(f"{P}/objects", json={"name": "sixth"}).status_code == 409
    assert len(c.get(f"{P}/objects").json()["objects"]) == 5
    assert c.delete(f"{P}/objects/{oid}").json() == {"deleted": oid}
    assert c.get(f"{P}/objects/{oid}").status_code == 404


def test_path_traversal_rejected(c):
    oid = c.post(f"{P}/objects", json={"name": "a"}).json()["id"]
    sid = c.post(f"{P}/objects/{oid}/sessions", json={"role": "train"}).json()["id"]
    for bad in ("..", "%2e%2e", "a%2f..%2f..", "..%5c..", "x" * 90):
        assert c.get(f"{P}/objects/{bad}").status_code in (404, 422)
        if bad != "..":
            assert c.get(f"{P}/objects/{oid}/sessions/{bad}").status_code in (404, 422)
            assert c.get(f"{P}/objects/{oid}/sessions/{sid}/frames/{bad}.jpg").status_code in (404, 422)
    assert c.get(f"{P}/objects/{oid}/sessions/{sid}/frames/abc.jpg").status_code == 404
    assert c.post(f"{P}/objects/{oid}/sessions", json={"role": "../x"}).status_code == 422


def test_frame_upload_validation(c):
    oid = c.post(f"{P}/objects", json={"name": "a"}).json()["id"]
    sid = c.post(f"{P}/objects/{oid}/sessions", json={"role": "train"}).json()["id"]
    u = f"{P}/objects/{oid}/sessions/{sid}/frames"
    ok = jpeg(frame(1))
    assert c.post(u, files={"file": ("a.jpg", ok, "image/jpeg")}, data={"t": "5"}).json() == {"fid": "000000", "fids": ["000000"], "count": 1}
    assert c.post(u, files={"file": ("a.jpg", b"GIF89a" + b"0" * 300, "image/jpeg")}).status_code == 422
    assert c.post(u, files={"file": ("a.jpg", ok[:500], "image/jpeg")}).status_code == 422
    assert c.post(u, files={"file": ("a.jpg", ok + b"0" * (5 * 1024 * 1024), "image/jpeg")}).status_code == 413
    assert c.post(u, files={"file": ("a.jpg", jpeg(frame(1, 4200, 100)), "image/jpeg")}).status_code == 422
    assert c.post(u, files={"file": ("a.jpg", jpeg(frame(1, 40, 40)), "image/jpeg")}).status_code == 422
    r = c.post(u, files=[("file", ("a.jpg", ok, "image/jpeg")), ("file", ("b.jpg", ok, "image/jpeg"))], data={"t": ["1", "2"]})
    assert r.json()["count"] == 3 and r.json()["fids"] == ["000001", "000002"]
    assert c.post(u, files=[("file", ("a.jpg", ok, "image/jpeg")), ("file", ("b.jpg", b"nope", "image/jpeg"))]).status_code == 422
    assert c.get(f"{P}/objects/{oid}/sessions/{sid}").json()["frames"] == 3
    assert c.post(f"{u[:-7]}/finish").status_code == 422                    # < 30 frames
    assert c.post(f"{P}/objects/{oid}/sessions", json={"role": "train"}).status_code == 409


def test_frame_cap(c, monkeypatch):
    import app.teach.store as st
    monkeypatch.setattr(st, "MAX_FRAMES", 4)
    oid = c.post(f"{P}/objects", json={"name": "a"}).json()["id"]
    sid = c.post(f"{P}/objects/{oid}/sessions", json={"role": "val"}).json()["id"]
    upload(c, oid, sid, 4)
    r = c.post(f"{P}/objects/{oid}/sessions/{sid}/frames", files={"file": ("a.jpg", jpeg(frame(1)), "image/jpeg")})
    assert r.status_code == 409 and "at most" in r.json()["error"]


def test_finish_select_seed_labels_flow(c):
    """Real select worker subprocess (cv2 only) + fake SAM worker."""
    oid = c.post(f"{P}/objects", json={"name": "a"}).json()["id"]
    sid = c.post(f"{P}/objects/{oid}/sessions", json={"role": "train"}).json()["id"]
    upload(c, oid, sid, 40, batch=8)
    r = c.post(f"{P}/objects/{oid}/sessions/{sid}/finish", json={"target_min": 10, "target_max": 20})
    assert r.status_code == 200 and r.json()["job"]["type"] == "select"
    assert c.post(f"{P}/objects/{oid}/sessions/{sid}/frames", files={"file": ("a.jpg", jpeg(frame(1)), "image/jpeg")}).status_code == 409
    j = wait_job(c, r.json()["job"]["id"])
    assert j["state"] == "done" and j["error"] is None, j
    assert j["progress"]["pct_total"] == 100.0 and j["progress"]["done"] == j["progress"]["total"] > 0
    assert "dir" not in j
    cnt = j["result"]
    assert cnt["captured"] == 40 and 10 <= cnt["selected"] <= 20
    st = c.get(f"{P}/objects/{oid}/sessions/{sid}").json()
    assert st["selected"] == cnt["selected"] and st["selection"]["captured"] == 40
    fr = c.get(f"{P}/objects/{oid}/sessions/{sid}/frames", params={"set": "selected"}).json()["frames"]
    fid = fr[0]["fid"]
    assert c.get(f"{P}/objects/{oid}/sessions/{sid}/frames/{fid}.jpg").headers["content-type"] == "image/jpeg"
    assert c.get(f"{P}/objects/{oid}/sessions/{sid}/thumbs/{fid}.jpg").status_code == 200
    assert c.get(f"{P}/objects/{oid}/sessions/{sid}/preview/{fid}.jpg").status_code == 200
    u = f"{P}/objects/{oid}/sessions/{sid}/seed"
    s = c.post(u, json={"frame_id": fid, "points": [{"x": 100, "y": 100, "label": 1}, {"x": 10, "y": 10, "label": 0}]})
    assert s.status_code == 200 and len(s.json()["polygon"]) == 4 and s.json()["preview"].startswith("data:image/jpeg")
    assert c.post(u, json={"frame_id": fid, "points": [{"x": 9999, "y": 1, "label": 1}]}).status_code == 422
    assert c.post(u, json={"frame_id": fid, "points": []}).status_code == 422
    assert c.post(u, json={"frame_id": "999999", "points": [{"x": 1, "y": 1}]}).status_code == 404
    assert c.get(f"{P}/objects/{oid}/sessions/{sid}/seeds").json()["primary"]["points"][1]["label"] == 0   # negative click kept
    assert c.get(f"{P}/sam").json()["running"] is True
    time.sleep(2.5)                                                     # idle -> SAM worker released
    assert c.get(f"{P}/status").json()["sam"]["running"] is False
    from app.teach.util import write_json_atomic
    sd = c.app.state.teach["store"].sdir(oid, sid)
    for f in fr[:3]:
        write_json_atomic(sd / "labels" / f"{f['fid']}.json", {"fid": f["fid"], "polygon": [[10, 10], [60, 10], [60, 80]], "bbox": [10, 10, 60, 80],
                                                                "area": 1750.0, "status": "auto", "flags": ["area_jump"], "seed": False, "w": 320, "h": 240})
    lab = c.get(f"{P}/objects/{oid}/sessions/{sid}/labels", params={"polygons": 1}).json()
    assert lab["summary"]["total"] == 3 and lab["summary"]["flag_counts"] == {"area_jump": 3} and "polygon" in lab["labels"][0]
    f0 = fr[0]["fid"]
    assert c.patch(f"{P}/objects/{oid}/sessions/{sid}/labels/{f0}", json={"status": "rejected"}).json()["status"] == "rejected"
    assert c.patch(f"{P}/objects/{oid}/sessions/{sid}/labels/{f0}", json={"status": "bogus"}).status_code == 422
    e = c.patch(f"{P}/objects/{oid}/sessions/{sid}/labels/{f0}", json={"polygon": [[0, 0], [100, 0], [100, 100], [0, 100]]}).json()
    assert e["status"] == "accepted" and e["area"] == 10000.0 and e["edited"]
    b = c.post(f"{P}/objects/{oid}/sessions/{sid}/labels/bulk", json={"fids": [f["fid"] for f in fr[:3]], "status": "accepted"})
    assert b.json()["updated"] == 3
    assert c.post(f"{P}/objects/{oid}/sessions/{sid}/labels/bulk", json={"fids": ["777777"], "status": "accepted"}).status_code == 404
    pv = c.get(f"{P}/objects/{oid}/send").json()
    assert pv["train"] == 3 and pv["val"] == 0 and pv["bytes"] > 0
    assert c.delete(f"{P}/objects/{oid}/sessions/{sid}").status_code == 200
    assert c.get(f"{P}/objects/{oid}/sessions/{sid}").status_code == 404
    jobs = c.get(f"{P}/jobs").json()
    assert jobs["active_job"] is None and jobs["jobs"][0]["type"] == "select"
    assert c.delete(f"{P}/objects/{oid}").status_code == 200
    assert c.get(f"{P}/jobs").json()["jobs"] == []                          # the object's jobs are deleted with it


def _with_selected(c, oid, sid):
    from app.teach.util import write_json_atomic
    sd = c.app.state.teach["store"].sdir(oid, sid)
    (sd / "selected").mkdir()
    (sd / "selected" / "000000.jpg").write_bytes(jpeg(frame(0)))
    write_json_atomic(sd / "selected" / "index.json", [{"fid": "000000", "t_client_ms": 0, "w": 320, "h": 240}])


def test_busy_409_cancel_and_cleanup_conflicts(cf):
    c = cf
    oid = c.post(f"{P}/objects", json={"name": "a"}).json()["id"]
    sid = c.post(f"{P}/objects/{oid}/sessions", json={"role": "train"}).json()["id"]
    upload(c, oid, sid, 30, batch=10)
    _with_selected(c, oid, sid)
    os.environ["FAKE_MODE"] = "hang"
    try:
        job = c.post(f"{P}/objects/{oid}/sessions/{sid}/finish", json={}).json()["job"]
        assert job["type"] == "select"
        pt = {"frame_id": "000000", "points": [{"x": 50, "y": 50, "label": 1}]}
        s = c.post(f"{P}/objects/{oid}/sessions/{sid}/seed", json=pt)
        assert s.status_code == 409 and "busy" in s.json()
        assert c.post(f"{P}/objects/{oid}/sessions/{sid}/propagate", json={"seed_frame_id": "000000", "points": pt["points"]}).status_code == 409
        assert c.delete(f"{P}/objects/{oid}").status_code == 409
        assert c.post(f"{P}/objects/{oid}/send").status_code == 409
        for _ in range(50):
            if c.get(f"{P}/jobs/{job['id']}").json()["progress"]["done"] == 3:
                break
            time.sleep(0.1)
        assert c.post(f"{P}/jobs/{job['id']}/cancel").status_code == 200
        assert wait_job(c, job["id"], 20)["state"] == "cancelled"
        assert c.post(f"{P}/jobs/{job['id']}/cancel").status_code == 409
    finally:
        os.environ.pop("FAKE_MODE")
    with c.stream("GET", f"{P}/jobs/{job['id']}/events") as s:
        body = "".join(s.iter_text())
    assert "event: progress" in body and "event: end" in body


def test_propagate_requires_seed_and_starts_job(cf):
    c = cf
    oid = c.post(f"{P}/objects", json={"name": "a"}).json()["id"]
    sid = c.post(f"{P}/objects/{oid}/sessions", json={"role": "train"}).json()["id"]
    assert c.post(f"{P}/objects/{oid}/sessions/{sid}/propagate", json={}).status_code == 422
    _with_selected(c, oid, sid)
    r = c.post(f"{P}/objects/{oid}/sessions/{sid}/propagate", json={"seed_frame_id": "000000", "points": [{"x": 5, "y": 5, "label": 1}], "direction": "forward"})
    assert r.status_code == 201 and r.json()["type"] == "propagate" and r.json()["params"]["seeds"][0]["frame_id"] == "000000"
    assert c.post(f"{P}/objects/{oid}/sessions/{sid}/propagate", json={"imgsz": 100}).status_code == 422
    assert wait_job(c, r.json()["id"])["state"] == "done"


def test_sam_worker_released_when_job_starts(cf):
    c = cf
    oid = c.post(f"{P}/objects", json={"name": "a"}).json()["id"]
    sid = c.post(f"{P}/objects/{oid}/sessions", json={"role": "train"}).json()["id"]
    upload(c, oid, sid, 30, batch=10)
    _with_selected(c, oid, sid)
    assert c.post(f"{P}/objects/{oid}/sessions/{sid}/seed", json={"frame_id": "000000", "points": [{"x": 50, "y": 50}]}).status_code == 200
    assert c.get(f"{P}/status").json()["sam"]["running"] is True
    j = c.post(f"{P}/objects/{oid}/sessions/{sid}/finish", json={}).json()["job"]
    assert j["type"] == "select" and c.get(f"{P}/status").json()["sam"]["running"] is False
    wait_job(c, j["id"])


@pytest.mark.skipif(sys.platform == "win32", reason="process groups (os.killpg) and /proc are Linux-only")
def test_cancel_kills_the_whole_process_group(tmp_path):
    from app.teach.jobs import JobManager
    from teach_helpers import FAKE_WORKER
    cfg = make_app(tmp_path).state.teach["cfg"]
    cfg.kill_grace_s = 1.0
    jm = JobManager(cfg, worker_cmd=lambda j: [sys.executable, FAKE_WORKER, j["type"], j["dir"]], monitor_interval=0.2)
    os.environ["FAKE_MODE"] = "hang"
    try:
        j = jm.start("select", {"object_id": "x"})
        child_file = cfg.jobs / j["id"] / "child.pid"
        for _ in range(100):
            if child_file.exists():
                break
            time.sleep(0.05)
        child = int(child_file.read_text())
        jm.cancel(j["id"])
        for _ in range(100):
            if jm.get(j["id"])["state"] == "cancelled":
                break
            time.sleep(0.1)
        time.sleep(0.5)
        with open(f"/proc/{child}/stat") if os.path.exists(f"/proc/{child}") else open(os.devnull) as f:
            st = f.read()
        assert not st or st.split(")")[1].split()[0] == "Z", "grandchild must die with the process group"
    finally:
        os.environ.pop("FAKE_MODE")
        jm.close()


def test_restart_marks_running_job_interrupted(tmp_path):
    import json
    app = make_app(tmp_path, fake_worker=True)
    cfg = app.state.teach["cfg"]
    d = cfg.jobs / "selec-1"
    d.mkdir(parents=True)
    (d / "state.json").write_text(json.dumps({"id": "selec-1", "type": "select", "state": "training", "phase": "x", "created": "t",
                                               "params": {"object_id": "o"}, "progress": {}, "log_tail": []}))
    from app.teach.jobs import JobManager
    jm = JobManager(cfg)
    assert jm.get("selec-1")["state"] == "interrupted" and jm.active_id() is None
    jm.close()
