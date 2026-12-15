"""Light FastAPI process (never imports torch/ultralytics). Heavy work runs in app.worker subprocesses.

Trainer software updates ("System updates" tab; app/software.py + the launcher, same mechanism as the detector's):
  GET  /api/train/system            {version, builtin_version, base, running, installed, available, update_available,
                                     last_failure, switching, job_running, blocked, server, last_check, check_error, ...}
  POST /api/train/system/check      list the trainer versions on the update server now (publisher key)
  POST /api/train/system/apply      {"version": "V<n>"|"builtin"} -> 202 {switching_to, request, system}; download (if not
                                     installed) + verify + stage, then a switch request to the launcher. 409 while a job
                                     runs / a switch is in progress / already running / other base / updates off; 404 not
                                     offered; 422 bad version, checksum or signature; 502 server problem; 503 no server
"""
import asyncio
import json
import re
import time
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import TRAINER_VERSION, dataset, export, library_api, pipeline_api, publish, registry, resources, submissions
from .store import Store
from .config import Config
from .estimate import estimate as do_estimate, load_benchmark
from .jobs import ACTIVE, JobManager, Busy, BadState, NotFound as JobNotFound
from .software import SoftwareUpdateError, TrainerSoftware
from .util import read_json, same_origin, slug

BASES = ("yolo26n-seg.pt", "yolo26s-seg.pt")
ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,80}$")
WEB_DIR = Path(__file__).resolve().parent.parent / "web"      # Train UI (served at /train/)


class TrainRequest(BaseModel):
    type: Literal["train"] = "train"
    dataset_id: str
    name: str = Field(min_length=1, max_length=60)
    imgsz: int = Field(480, ge=224, le=1280)
    epochs: int = Field(60, ge=1, le=300)
    batch: int = Field(8, ge=1, le=32)
    freeze: int = Field(10, ge=0, le=23)
    patience: int = Field(15, ge=0, le=100)
    time_hours: Optional[float] = Field(None, gt=0, le=24)
    workers: int = Field(2, ge=0, le=8)
    base: Literal["yolo26n-seg.pt", "yolo26s-seg.pt"] = "yolo26n-seg.pt"
    force: bool = False


class PublishRequest(BaseModel):
    key: Optional[str] = Field(None, max_length=40)            # model line; default = slug of the model name
    notes: str = Field("", max_length=500)
    customers: list[str] = Field(default_factory=list, max_length=200)   # empty = all customers


class BenchRequest(BaseModel):
    imgsz_list: list[int] = Field([640, 480, 416], min_length=1, max_length=6)
    batch: list[int] = Field([4, 8], min_length=1, max_length=4)
    images: int = Field(32, ge=8, le=128)


def create_app(cfg: Config | None = None, worker_cmd=None, web_dir: Path | None = None, update_transport=None) -> FastAPI:
    cfg = cfg or Config.from_env()
    jm = JobManager(cfg, worker_cmd=worker_cmd)
    store = Store(cfg)
    importer = submissions.Importer(cfg, transport=update_transport)    # customer objects from the update server
    software = TrainerSoftware(cfg, jm, transport=update_transport)    # trainer versions ("System updates")
    jm.start_guard = software.switch_in_progress                        # no new job while a version switch is prepared / running
    app = FastAPI(title="yolo-cam trainer", docs_url="/api/train/docs", openapi_url="/api/train/openapi.json")
    app.state.jm, app.state.cfg, app.state.store, app.state.importer = jm, cfg, store, importer
    app.state.software = software
    app.add_event_handler("startup", importer.start)       # polls only when publishing is configured and SUBMISSIONS_POLL_S > 0
    app.add_event_handler("startup", software.start)       # every TRAINER_SOFTWARE_CHECK_S, only with software updates on
    app.add_event_handler("shutdown", importer.stop)
    app.add_event_handler("shutdown", software.stop)
    app.add_event_handler("shutdown", jm.shutdown)         # stop a running job's workers, record it as interrupted

    @app.middleware("http")
    async def refuse_cross_site(request, call_next):
        # every state-changing API call (jobs, uploads, deletes, publish...) must come from the trainer's own page
        if request.method in ("POST", "PUT", "PATCH", "DELETE") and request.url.path.startswith("/api/") and not same_origin(request.headers):
            return JSONResponse({"error": "cross-site request refused"}, status_code=403)
        return await call_next(request)
    pipeline_api.register(app, cfg, jm, store)
    library_api.register(app, cfg, jm)                   # background photo library (Backgrounds tab)

    def err(code, msg, **extra):
        return JSONResponse({"error": msg, **extra}, status_code=code)

    def _job(jid):
        try:
            return jm.get(jid)
        except JobNotFound:
            raise HTTPException(404, "job not found")

    @app.get("/api/train/health")
    def health():
        return {"ok": True, "time": time.time(), "version": TRAINER_VERSION, "running": software.running}

    @app.get("/api/train/status")
    def status():
        lim, use = resources.cgroup_mem_mb()
        b = load_benchmark(cfg)
        return {"active_job": jm.active_id(), "cpus": resources.available_cpus(),
                "free_mem_mb": resources.free_memory_mb(), "cgroup_limit_mb": lim, "cgroup_used_mb": use,
                "free_disk_mb": round(resources.free_disk_mb(cfg.data)), "threads": cfg.threads,
                "benchmark": {"measured": bool(b), "created": b and b.get("created")}, "keep_models": cfg.keep_models}

    # ---- jobs ----
    @app.post("/api/train/jobs", status_code=201)
    def create_job(req: TrainRequest):
        rep = dataset.validate_dataset(cfg.datasets / req.dataset_id) if ID_RE.match(req.dataset_id) else {"ok": False, "errors": ["bad dataset_id"]}
        if not rep["ok"]:
            return err(422, "dataset validation failed", report=rep)
        pre = resources.preflight(cfg, req.imgsz, req.batch, load_benchmark(cfg), req.force)
        if not pre["ok"]:
            return err(409, "; ".join(pre["errors"]), preflight=pre)
        mid = f"m{time.strftime('%Y%m%d-%H%M%S')}-{slug(req.name)}"
        params = req.model_dump(exclude={"force", "type"}) | {"model_id": mid}
        try:
            job = jm.start("train", params, {"model_id": None, "preflight": pre, "dataset_report": rep})
        except Busy as e:
            return err(409, str(e), active_job=e.job_id)
        return job

    @app.post("/api/train/benchmark", status_code=201)
    def benchmark(req: BenchRequest):
        if any(i < 224 or i > 1024 for i in req.imgsz_list) or any(b < 1 or b > 16 for b in req.batch):
            return err(422, "imgsz must be 224..1024 and batch 1..16")
        pre = resources.preflight(cfg, max(req.imgsz_list), max(req.batch), load_benchmark(cfg))
        if not pre["ok"]:
            return err(409, "; ".join(pre["errors"]), preflight=pre)
        try:
            return jm.start("benchmark", req.model_dump(), {"preflight": pre})
        except Busy as e:
            return err(409, str(e), active_job=e.job_id)

    @app.get("/api/train/jobs")
    def list_jobs(type: Optional[str] = None, limit: int = Query(50, ge=1, le=200)):
        return {"jobs": jm.list(type, limit), "active_job": jm.active_id()}

    @app.get("/api/train/jobs/{jid}")
    def get_job(jid: str):
        return _job(jid)

    @app.get("/api/train/jobs/{jid}/events")
    async def events(jid: str):
        _job(jid)

        async def gen():
            last = None
            while True:
                j = jm.get(jid)
                data = json.dumps(j)
                if data != last:
                    yield f"event: progress\ndata: {data}\n\n"
                    last = data
                else:
                    yield ": keepalive\n\n"
                if j["state"] not in ACTIVE:
                    yield "event: end\ndata: {}\n\n"
                    return
                await asyncio.sleep(1.0)
        return StreamingResponse(gen(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.post("/api/train/jobs/{jid}/cancel")
    def cancel(jid: str):
        try:
            return jm.cancel(jid)
        except JobNotFound:
            raise HTTPException(404, "job not found")
        except BadState as e:
            return err(409, str(e))

    @app.post("/api/train/jobs/{jid}/resume")
    def resume(jid: str):
        try:
            return jm.resume(jid)
        except JobNotFound:
            raise HTTPException(404, "job not found")
        except Busy as e:
            return err(409, str(e), active_job=e.job_id)
        except BadState as e:
            return err(409, str(e))

    # ---- estimate / datasets ----
    @app.get("/api/train/estimate")
    def estimate(images: int = Query(..., ge=1, le=100000), epochs: int = Query(60, ge=1, le=1000),
                 imgsz: int = Query(480, ge=64, le=2048), batch: int = Query(8, ge=1, le=128),
                 val_images: Optional[int] = Query(None, ge=0)):
        e = do_estimate(cfg, images, epochs, imgsz, batch, val_images)
        e["preflight"] = resources.preflight(cfg, imgsz, batch, load_benchmark(cfg))
        return e

    @app.get("/api/train/datasets")
    def datasets():
        return {"datasets": dataset.list_datasets(cfg)}

    @app.get("/api/train/datasets/{did}/validate")
    def validate(did: str):
        if not ID_RE.match(did):
            raise HTTPException(404, "dataset not found")
        if not (cfg.datasets / did).is_dir():
            raise HTTPException(404, "dataset not found")
        return dataset.validate_dataset(cfg.datasets / did)

    # ---- registry ----
    def _customers(m):
        """Customers whose objects trained this model (from the dataset's build.json; [] if the dataset is gone)."""
        did = m.get("dataset_id")
        b = read_json(cfg.datasets / did / "build.json") if isinstance(did, str) and ID_RE.match(did) else None
        return list(b.get("customers") or []) if isinstance(b, dict) else []

    @app.get("/api/train/models")
    def models():
        return {"models": [{**m, "customers": _customers(m)} for m in registry.list_models(cfg)], "keep": cfg.keep_models}

    @app.get("/api/train/models/{mid}/export")
    def export_model(mid: str):
        """Download the model PACKAGE (model.onnx + manifest.json) to install on a detector. Never best.pt or images."""
        try:
            data, man = export.build_package(cfg, mid)
        except registry.NotFound:
            raise HTTPException(404, "model not found")
        return Response(data, media_type="application/zip", headers={
            "Content-Disposition": f'attachment; filename="{export.filename(man)}"', "Cache-Control": "no-store",
            "X-Model-Sha256": man["sha256"]})

    @app.get("/api/train/models/{mid}")
    def get_model(mid: str):
        try:
            return registry.get_model(cfg, mid)
        except registry.NotFound:
            raise HTTPException(404, "model not found")

    @app.delete("/api/train/models/{mid}")
    def delete_model(mid: str):
        try:
            registry.delete_model(cfg, mid)
        except registry.NotFound:
            raise HTTPException(404, "model not found")
        return {"deleted": mid}

    # ---- publish to the update server (company admin side; the trainer never talks to detectors) ----
    def _pub(fn, *a, **kw):
        try:
            return fn(cfg, *a, transport=update_transport, **kw)
        except publish.PublishError as e:
            return err(e.status, e.msg)

    @app.get("/api/train/publish")
    def publish_status():
        return publish.status(cfg)

    @app.post("/api/train/models/{mid}/publish", status_code=201)
    def publish_model(mid: str, req: PublishRequest):
        if not publish.enabled(cfg):
            return err(503, publish.status(cfg)["hint"])
        try:
            meta = registry.get_model(cfg, mid)
        except registry.NotFound:
            raise HTTPException(404, "model not found")
        key = (req.key or "").strip() or publish.key_slug(meta.get("name") or mid)
        if not publish.KEY_RE.match(key):
            return err(422, "key must be 1-40 characters of a-z, 0-9 and '-', starting with a letter or digit")
        customers = [c.strip() for c in req.customers if c and c.strip()]
        try:
            data, man = export.build_package(cfg, mid)
        except registry.NotFound:
            raise HTTPException(404, "model not found")
        r = _pub(publish.publish, data, export.filename(man), key, req.notes.strip(), customers)
        if isinstance(r, JSONResponse):
            return r
        return JSONResponse(r, status_code=201)

    @app.get("/api/train/publish/releases")
    def publish_releases():
        return _pub(publish.releases)

    @app.delete("/api/train/publish/releases/{key}/{release}")
    def publish_unpublish(key: str, release: int):
        if not publish.KEY_RE.match(key) or release < 1:
            raise HTTPException(404, "release not found")
        return _pub(publish.unpublish, key, release)

    @app.get("/api/train/publish/clients")
    def publish_clients():
        return _pub(publish.clients)

    # ---- objects taught by customers (detector -> update server -> here) ----
    @app.get("/api/train/submissions")
    def submissions_status():
        return importer.status()

    @app.post("/api/train/submissions/check")
    def submissions_check():
        try:
            r = importer.check()
        except submissions.ImportFailed as e:
            return err(e.status, e.msg)
        return {**r, "status": importer.status()}

    # ---- trainer software updates ("System updates" tab; the launcher does the actual switch) ----
    @app.get("/api/train/system")
    def system():
        return JSONResponse(software.view(), headers={"Cache-Control": "no-store"})

    @app.post("/api/train/system/check")
    def system_check():
        try:
            software.check()
        except SoftwareUpdateError as e:
            return err(e.status, e.msg)
        return JSONResponse(software.view(), headers={"Cache-Control": "no-store"})

    @app.post("/api/train/system/apply")
    async def system_apply(request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return err(422, "body must be a JSON object {\"version\": ...}")
        try:
            out = await asyncio.get_running_loop().run_in_executor(None, software.apply, body.get("version"))
        except SoftwareUpdateError as e:
            return err(e.status, e.msg)
        return JSONResponse({**out, "system": software.view()}, status_code=202)

    # ---- Train UI ----
    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/train/", status_code=307)

    @app.get("/train", include_in_schema=False)
    def train_noslash():
        return RedirectResponse("/train/", status_code=307)

    @app.middleware("http")
    async def no_cache_ui(request, call_next):
        resp = await call_next(request)
        if request.url.path.startswith("/train/"):
            resp.headers["Cache-Control"] = "no-store"      # never keep UI files: after a version switch the browser must load the new ones
        return resp

    web = web_dir or WEB_DIR
    if web.is_dir():
        app.mount("/train", StaticFiles(directory=str(web), html=True), name="train-ui")
    return app


def _default_app():
    return create_app()


app = None
try:
    import os
    if os.environ.get("TRAINER_NO_AUTOAPP") != "1":
        app = create_app()
except OSError:          # /data not writable at import time (tests import create_app instead)
    app = None
