import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import registry
from app.main import create_app
from app.util import write_json_atomic
from conftest import make_dataset
from test_registry import mk

FAKE = str(Path(__file__).parent / "fake_worker.py")


@pytest.fixture
def client(cfg):
    app = create_app(cfg, worker_cmd=lambda j, r: [sys.executable, FAKE, j["type"], j["dir"]])
    with TestClient(app) as c:
        yield c
    app.state.jm.close()


def test_api_process_stays_light():
    import app.main  # noqa
    assert "torch" not in sys.modules and "ultralytics" not in sys.modules


def test_health_status_and_estimate_unmeasured(client):
    assert client.get("/api/train/health").json()["ok"]
    assert client.get("/api/train/status").json()["active_job"] is None
    e = client.get("/api/train/estimate", params={"images": 200, "epochs": 60, "imgsz": 480, "batch": 8}).json()
    assert e["measured"] is False and e["minutes_total"] > 0 and e["iters_per_epoch"] == 25


def test_estimate_uses_benchmark(client, cfg):
    write_json_atomic(cfg.benchmark, {"created": "t", "rows": [
        {"imgsz": 480, "batch": 8, "sec_per_iter": 2.0, "overhead_per_val_img": 0.1},
        {"imgsz": 640, "batch": 8, "sec_per_iter": 3.5}]})
    p = {"images": 80, "epochs": 10, "imgsz": 480, "batch": 8, "val_images": 10}
    e = client.get("/api/train/estimate", params=p).json()
    assert e["measured"] and e["basis"] == "exact" and e["sec_per_epoch"] == pytest.approx(10 * 2.0 + 10 * 0.1 + 2.0)
    assert e["seconds_total"] == round(e["sec_per_epoch"] * 10)
    e2 = client.get("/api/train/estimate", params=p | {"imgsz": 416, "batch": 4}).json()
    assert e2["measured"] and e2["basis"].startswith("scaled")


def test_train_validation_errors(client, cfg):
    r = client.post("/api/train/jobs", json={"dataset_id": "nope", "name": "x"})
    assert r.status_code == 422 and r.json()["report"]["errors"]
    assert client.post("/api/train/jobs", json={"dataset_id": "d", "name": "x", "epochs": 0}).status_code == 422
    assert client.post("/api/train/jobs", json={"dataset_id": "d", "name": "x", "base": "evil.pt"}).status_code == 422
    assert client.post("/api/train/jobs", json={"dataset_id": "../x", "name": "x"}).status_code == 422


def test_train_job_lifecycle_and_events(client, cfg):
    make_dataset(cfg.datasets / "ds1")
    r = client.post("/api/train/jobs", json={"dataset_id": "ds1", "name": "My Bottle"})
    assert r.status_code == 201, r.text
    j = r.json()
    assert j["params"]["imgsz"] == 480 and j["params"]["epochs"] == 60 and j["params"]["model_id"].endswith("my-bottle")
    for _ in range(100):
        g = client.get(f"/api/train/jobs/{j['id']}").json()
        if g["state"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert g["state"] == "done"
    with client.stream("GET", f"/api/train/jobs/{j['id']}/events") as s:
        body = "".join(s.iter_text())
    assert "event: progress" in body and "event: end" in body and '"pct_total"' in body
    lst = client.get("/api/train/jobs").json()
    assert lst["jobs"][0]["id"] == j["id"] and lst["active_job"] is None
    assert client.get("/api/train/jobs/missing").status_code == 404
    assert client.post(f"/api/train/jobs/{j['id']}/cancel").status_code == 409
    assert client.post(f"/api/train/jobs/{j['id']}/resume").status_code == 409


def test_models_registry_endpoints(client, cfg):
    mk(cfg, "m1", "1"); mk(cfg, "m2", "2")
    r = client.get("/api/train/models").json()
    assert [m["id"] for m in r["models"]] == ["m2", "m1"] and "active" not in r
    assert client.get("/api/train/models/m1").json()["id"] == "m1"
    assert client.post("/api/train/models/active", json={"id": "m1"}).status_code in (404, 405)   # activation is gone
    assert client.delete("/api/train/models/m2").json() == {"deleted": "m2"}
    assert client.get("/api/train/models/m2").status_code == 404
    assert "active_model" not in client.get("/api/train/status").json()


def test_train_ui_served(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/train/"
    assert client.get("/train", follow_redirects=False).headers["location"] == "/train/"
    r = client.get("/train/")
    assert r.status_code == 200 and "train.js" in r.text and "app.js" not in r.text and r.headers["cache-control"] == "no-store"
    assert client.get("/train/trainlib.js").status_code == 200


def test_dataset_endpoints(client, cfg):
    make_dataset(cfg.datasets / "ok1"); make_dataset(cfg.datasets / "bad1", bad="coords")
    assert client.get("/api/train/datasets/ok1/validate").json()["ok"] is True
    assert client.get("/api/train/datasets/bad1/validate").json()["ok"] is False
    assert client.get("/api/train/datasets/none/validate").status_code == 404
    assert {d["id"] for d in client.get("/api/train/datasets").json()["datasets"]} == {"ok1", "bad1"}
