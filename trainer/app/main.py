"""Light FastAPI process (never imports torch/ultralytics). Heavy work runs in app.worker subprocesses."""
import asyncio
import json
import re
import time
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import dataset, export, pipeline_api, registry, resources
from .samclient import SamServer
from .store import Store
from .config import Config
from .estimate import estimate as do_estimate, load_benchmark
from .jobs import ACTIVE, JobManager, Busy, BadState, NotFound as JobNotFound
from .util import slug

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


class BenchRequest(BaseModel):
    imgsz_list: list[int] = Field([640, 480, 416], min_length=1, max_length=6)
    batch: list[int] = Field([4, 8], min_length=1, max_length=4)
    images: int = Field(32, ge=8, le=128)


def create_app(cfg: Config | None = None, worker_cmd=None, sam_cmd=None, web_dir: Path | None = None) -> FastAPI:
    cfg = cfg or Config.from_env()
    jm = JobManager(cfg, worker_cmd=worker_cmd)
    sam = SamServer(cfg, cmd=sam_cmd)
    jm.before_start = sam.stop           # a job starting releases the interactive SAM worker
    store = Store(cfg)
    app = FastAPI(title="yolo-cam trainer", docs_url="/api/train/docs", openapi_url="/api/train/openapi.json")
    app.state.jm, app.state.cfg, app.state.sam, app.state.store = jm, cfg, sam, store
    app.add_event_handler("shutdown", sam.close)
    pipeline_api.register(app, cfg, jm, sam, store)

    def err(code, msg, **extra):
        return JSONResponse({"error": msg, **extra}, status_code=code)

    def _job(jid):
        try:
            return jm.get(jid)
        except JobNotFound:
            raise HTTPException(404, "job not found")

    @app.get("/api/train/health")
    def health():
        return {"ok": True, "time": time.time()}

    @app.get("/api/train/status")
    def status():
        lim, use = resources.cgroup_mem_mb()
        b = load_benchmark(cfg)
        return {"active_job": jm.active_id(), "cpus": resources.available_cpus(),
                "free_mem_mb": resources.free_memory_mb(), "cgroup_limit_mb": lim, "cgroup_used_mb": use,
                "free_disk_mb": round(resources.free_disk_mb(cfg.data)), "threads": cfg.threads,
                "benchmark": {"measured": bool(b), "created": b and b.get("created")}, "keep_models": cfg.keep_models, "sam": sam.status()}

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
    @app.get("/api/train/models")
    def models():
        return {"models": registry.list_models(cfg), "keep": cfg.keep_models}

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
            resp.headers["Cache-Control"] = "no-cache"      # always revalidate: UI updates must not need a hard reload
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
