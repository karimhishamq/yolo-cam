"""Detector API (FastAPI + uvicorn): WebSocket inference, model listing, health, and the Detect UI.

  WS   /api/detect/ws       {"type":"config","model":"fast|accurate|custom|custom:<id>","conf":0.35,"exclude":[0]} + binary JPEG
                            frames, one at a time; reply per frame {w,h,ms,model,dets:[{x1,y1,x2,y2,conf,cls,name,poly}]}
                            (custom adds model_id, classes) or {"error": ...}
  GET  /api/detect/models   built-in COCO models + installed custom models
  GET  /api/detect/info     service summary;  GET /api/detect/health  200 once the built-in models are loaded
  GET  /detect/             Detect UI (static files from ../web);  /  -> /detect/
Run: python -m uvicorn app.server:app --host 0.0.0.0 --port 8765 --ws-max-size 8388608
  POST /api/detect/models/import   upload a package zip (raw body or multipart field "file")  } only when
  DELETE /api/detect/models/{id}   remove an installed custom model ("custom:<id>" or "<id>")  } DETECTOR_ALLOW_IMPORT=1
Both reuse app.install_model (same validation + atomic install as the support CLI). NO AUTH: keep the port on
127.0.0.1 / trusted networks. The flag exists so customer builds can turn the import off once remote updates exist.
Remote model updates (app.updates; only when UPDATE_SERVER_URL is set, NOT gated by DETECTOR_ALLOW_IMPORT):
  GET  /api/detect/updates                  {enabled, last_check, last_error, available:[offers], models:[per key: releases]}
  POST /api/detect/updates/check            check now (rate-limited)
  POST /api/detect/updates/{key}/apply      optional JSON {"release": N} (default: latest offered; older = rollback)
Teach a new object (app.teach; needs UPDATE_SERVER_URL + UPDATE_CLIENT_KEY, switch off with DETECTOR_TEACH=0):
  /api/detect/teach/*   record -> select -> outline (SAM2) -> review -> send to the company (see app/teach/api.py).
  SAM2 (torch/ultralytics) runs ONLY in teaching subprocesses; this process and its inference pool never import torch.
"""
import asyncio
import json
import logging
import math
import os
import tempfile
from urllib.parse import urlsplit
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from .coco import COCO_NAMES
from . import DETECTOR_VERSION, install_model
from .updates import UpdateError, Updater
from .package import ID_RE, PackageError
from .registry import PREFIX, ModelCache, Registry, is_custom_selector, public

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("detector")

API_VERSION = 1
BUILTIN = {"fast": "COCO Fast (n)", "accurate": "COCO Accurate (s)"}
MAX_SIDE = 4096          # reject absurd resolutions before decoding
MAX_PIXELS = 16_000_000
MAX_BYTES = 8 * 2**20    # same frame cap as the old websockets server (uvicorn --ws-max-size enforces it on the wire too)
WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@dataclass
class Settings:
    data: Path = Path("/data")
    builtin: dict = field(default_factory=lambda: {"fast": "/models/fast.onnx", "accurate": "/models/accurate.onnx"})
    threads: int = os.cpu_count() or 4
    cache_size: int = 3
    allow_import: bool = True             # temporary UI/API import (DETECTOR_ALLOW_IMPORT, default "1")
    max_import_mb: int = 200
    web: Path = WEB_DIR
    update_url: str = ""                  # UPDATE_SERVER_URL; empty = remote updates off (UI shows nothing)
    update_key: str = ""                  # UPDATE_CLIENT_KEY (this customer's key on the update server)
    update_check_s: int = 21600           # UPDATE_CHECK_S; the server's check_interval_s overrides it; floor 10 s
    update_max_mb: int = 300              # UPDATE_MAX_MB: largest package download accepted
    update_min_manual_s: float = 5.0      # "check now" rate limit
    update_start_delay_s: float = 3.0     # first check this long after startup
    teach: bool = True                    # DETECTOR_TEACH (default "1"): "Teach a new object" (also needs update_url + key)
    weights: Path = Path("/weights")      # WEIGHTS_DIR: SAM weights for teaching (baked into the image)
    teach_threads: int = 0                # TEACH_THREADS: torch threads of teaching jobs (0 = CPUs available)
    sam_idle_s: float = 300.0             # SAM_IDLE_S: release the interactive SAM worker after this idle time
    teach_max_submission_mb: int = 500    # TEACH_MAX_SUBMISSION_MB

    @classmethod
    def from_env(cls) -> "Settings":
        e = os.environ
        return cls(data=Path(e.get("DETECTOR_DATA", "/data")),
                   builtin={"fast": e.get("FAST_MODEL", "/models/fast.onnx"), "accurate": e.get("ACCURATE_MODEL", "/models/accurate.onnx")},
                   threads=int(e.get("DETECTOR_THREADS") or 0) or os.cpu_count() or 4,
                   cache_size=int(e.get("CUSTOM_MODEL_CACHE") or 3),
                   allow_import=e.get("DETECTOR_ALLOW_IMPORT", "1").strip().lower() not in ("0", "false", "no", "off"),
                   max_import_mb=int(e.get("DETECTOR_MAX_IMPORT_MB") or 200),
                   web=Path(e.get("DETECTOR_WEB") or WEB_DIR),
                   update_url=(e.get("UPDATE_SERVER_URL") or "").strip(), update_key=(e.get("UPDATE_CLIENT_KEY") or "").strip(),
                   update_check_s=int(e.get("UPDATE_CHECK_S") or 21600), update_max_mb=int(e.get("UPDATE_MAX_MB") or 300),
                   teach=e.get("DETECTOR_TEACH", "1").strip().lower() not in ("0", "false", "no", "off"),
                   weights=Path(e.get("WEIGHTS_DIR") or "/weights"), teach_threads=int(e.get("TEACH_THREADS") or 0),
                   sam_idle_s=float(e.get("SAM_IDLE_S") or 300), teach_max_submission_mb=int(e.get("TEACH_MAX_SUBMISSION_MB") or 500))

    def teach_config(self):
        from .teach.config import TeachConfig, threads_from
        return TeachConfig(data=self.data / "teach", weights=self.weights, threads=threads_from(self.teach_threads or None),
                           sam_idle_s=self.sam_idle_s, update_url=self.update_url.strip().rstrip("/"), client_key=self.update_key,
                           max_submission_mb=self.teach_max_submission_mb, enabled=self.teach)


def _default_loader(path, names, threads):
    from .detector import Detector
    return Detector(path, names, threads)


# ---------------- input validation (unchanged semantics from the websockets server) ----------------
def jpeg_size(data):
    """Return (w, h) from JPEG SOF header without decoding, or None if not a parseable JPEG."""
    if len(data) < 4 or data[0] != 0xFF or data[1] != 0xD8:
        return None
    i, n = 2, len(data)
    while i + 9 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        m = data[i + 1]
        if m == 0xFF:
            i += 1
            continue
        if m in (0x01, 0xD8) or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            return (data[i + 7] << 8 | data[i + 8], data[i + 5] << 8 | data[i + 6])
        i += 2 + (data[i + 2] << 8 | data[i + 3])
    return None


def same_origin(headers) -> bool:
    """Browsers send Origin on cross-site POST/DELETE and WebSocket handshakes. Without a check, any page open in the
    user's browser could import/remove models on http://localhost:<port> (a form or text/plain POST needs no CORS
    preflight) or drive the detector over the WebSocket. No Origin = not a browser (curl, scripts, tests): allowed.
    (A reverse proxy in front must forward the original Host header, as Caddy and nginx `proxy_set_header Host` do.)"""
    origin = headers.get("origin")
    if origin is None:
        return True
    try:
        netloc = urlsplit(origin).netloc.lower()
    except ValueError:
        return False
    return bool(netloc) and netloc == (headers.get("host") or "").lower()       # "null" (sandboxed/file pages) -> refused


def parse_conf(value, prev):
    """Clamp a client conf to [0.01, 0.99]; non-numeric or non-finite (NaN/inf) values keep the previous one."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return prev
    return min(max(v, 0.01), 0.99) if math.isfinite(v) else prev


def parse_exclude(value, prev):
    """List of class ids (max 80). Anything malformed keeps the previous set."""
    if not isinstance(value, list):
        return prev
    try:
        return frozenset(int(i) for i in value[:80])
    except (TypeError, ValueError, OverflowError):
        return prev


def effective_exclude(model, exclude):
    """The page's exclude list holds COCO ids (persons=0); it means nothing for a custom model."""
    return exclude if model in BUILTIN else frozenset()


def decode_frame(data):
    """(bgr image, None) or (None, error reply). Cheap header checks run before any decoding."""
    if data and len(data) > MAX_BYTES:
        return None, {"error": "image too large"}
    size = jpeg_size(data) if data else None
    if size is None or size[0] < 1 or size[1] < 1:
        return None, {"error": "bad image"}
    if max(size) > MAX_SIDE or size[0] * size[1] > MAX_PIXELS:
        return None, {"error": "image too large"}
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None, {"error": "bad image"}
    return img, None


def infer(det, data, conf, exclude=frozenset()):
    """Validate + run one frame. Never raises. Returns {w,h,ms,dets} or {"error": ...}."""
    try:
        img, err = decode_frame(data)
        if err:
            return err
        if det is None:
            return {"error": "model unavailable"}
        w, h, ms, d = det.detect(img, conf, exclude)       # exclusion applied before mask work
        return {"w": w, "h": h, "ms": round(ms, 1), "dets": d}
    except Exception:  # noqa: BLE001
        log.exception("inference failed")
        return {"error": "inference failed"}


# ---------------- app ----------------
def create_app(settings: Settings | None = None, loader=None, update_transport=None, teach_worker_cmd=None, teach_sam_cmd=None) -> FastAPI:
    """teach_worker_cmd / teach_sam_cmd: test hooks replacing the teaching subprocesses (fake workers, no torch)."""
    s = settings or Settings.from_env()
    loader = loader or _default_loader
    registry = Registry(s.data / "models")
    cache = ModelCache(loader, s.threads, s.cache_size)
    builtin, errors = {}, {}
    loader_pool = ThreadPoolExecutor(1, thread_name_prefix="load")   # model loads never block the inference thread
    pool = ThreadPoolExecutor(1, thread_name_prefix="infer")         # one inference at a time -> all cores go to one frame

    def load_builtin():
        for k, p in s.builtin.items():
            try:
                builtin[k] = loader(p, COCO_NAMES, s.threads)
                log.info("loaded %s (%s) threads=%d", k, p, s.threads)
            except Exception as e:  # noqa: BLE001 - keep serving health/UI; /health stays 503
                errors[k] = str(e)
                log.exception("could not load built-in model %s (%s)", k, p)

    async def _update_install(path, extra):
        return await asyncio.get_running_loop().run_in_executor(loader_pool, lambda: install_model.install(
            path, root=registry.root, replace=True, loader=loader, source="update", extra=extra))

    async def _update_remove(mid):
        await asyncio.get_running_loop().run_in_executor(loader_pool, lambda: install_model.remove(mid, root=registry.root))

    updater = Updater(s.update_url, s.update_key, registry, _update_install, _update_remove, check_s=s.update_check_s,
                      max_mb=s.update_max_mb, min_manual_s=s.update_min_manual_s, start_delay_s=s.update_start_delay_s,
                      transport=update_transport)

    @asynccontextmanager
    async def lifespan(app):
        try:
            registry.root.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            log.warning("custom model dir %s not writable: %s", registry.root, e)
        task = asyncio.get_running_loop().run_in_executor(loader_pool, load_builtin)
        app.state.builtin_task = task
        upd_task = asyncio.create_task(updater.run()) if updater.enabled else None
        if updater.enabled:
            log.info("remote model updates: %s (detector %s)", updater.url, DETECTOR_VERSION)
        yield
        if upd_task:
            upd_task.cancel()
        tsam.close()
        tjobs.close()
        loader_pool.shutdown(wait=False, cancel_futures=True)
        pool.shutdown(wait=False, cancel_futures=True)

    app = FastAPI(title="yolo-cam detector", lifespan=lifespan, docs_url="/api/detect/docs", openapi_url="/api/detect/openapi.json")
    app.state.settings, app.state.registry, app.state.cache, app.state.builtin = s, registry, cache, builtin
    app.state.updater = updater

    # ---- Teach a new object: own store/jobs/SAM worker; heavy work only in subprocesses (never in `pool` above) ----
    from .teach import api as teach_api
    from .teach.jobs import JobManager as TeachJobs
    from .teach.samclient import SamServer
    from .teach.store import Store as TeachStore
    tcfg = s.teach_config()
    try:
        tcfg.ensure()
    except OSError as e:
        log.warning("teaching data dir %s not writable: %s", tcfg.data, e)
    tjobs = TeachJobs(tcfg, worker_cmd=teach_worker_cmd)
    tsam = SamServer(tcfg, cmd=teach_sam_cmd)
    tjobs.before_start = tsam.stop           # a select/propagate job releases the interactive SAM worker first
    tstore = TeachStore(tcfg)
    app.state.teach = {"cfg": tcfg, "jobs": tjobs, "sam": tsam, "store": tstore}

    @app.middleware("http")
    async def refuse_cross_site_teach(request, call_next):
        # every state-changing teaching call (uploads, SAM clicks, label edits, deletes, Send) must come from this page
        if request.method in ("POST", "PUT", "PATCH", "DELETE") and request.url.path.startswith("/api/detect/teach/") \
                and not same_origin(request.headers):
            return JSONResponse({"error": "cross-site request refused"}, status_code=403)
        return await call_next(request)
    teach_api.register(app, tcfg, tjobs, tsam, tstore, transport=update_transport)

    def ready():
        return all(k in builtin for k in s.builtin)

    @app.get("/api/detect/health")
    def health():
        if ready():
            return {"ok": True}
        return JSONResponse({"error": "built-in models failed to load" if errors else "loading", "ok": False}, status_code=503,
                            headers={"Cache-Control": "no-store"})

    @app.get("/api/detect/info")
    def info():
        lst = registry.list()
        return JSONResponse({"service": "yolo-cam-detector", "api": API_VERSION, "ready": ready(), "threads": s.threads,
                             "builtin": sorted(builtin), "allow_import": s.allow_import, "version": DETECTOR_VERSION, "updates": updater.enabled,
                             "teach": tcfg.can_send(), "custom_models": len(lst), "default_custom": public(lst[0])["id"] if lst else None},
                            headers={"Cache-Control": "no-store"})

    @app.get("/api/detect/models")
    def models():
        out = []
        for k, name in BUILTIN.items():
            det = builtin.get(k)
            out.append({"id": k, "kind": "coco", "name": name, "version": None, "classes": COCO_NAMES,
                        "imgsz": getattr(det, "size", 640), "task": None, "installed": None, "loaded": det is not None})
        lst = registry.list()
        out += [public(e) for e in lst]
        return JSONResponse({"models": out, "default_custom": public(lst[0])["id"] if lst else None, "allow_import": s.allow_import,
                             "updates": updater.enabled},
                            headers={"Cache-Control": "no-store"})

    # ---- temporary import / remove (flag-gated, no auth: trusted networks only) ----
    def err(code, msg):
        return JSONResponse({"error": msg}, status_code=code)

    @app.post("/api/detect/models/import")
    async def import_model(request: Request, replace: bool = False):
        if not s.allow_import:
            return err(403, "model import is disabled on this detector (DETECTOR_ALLOW_IMPORT=0)")
        if not same_origin(request.headers):
            return err(403, "cross-site request refused")
        cap = s.max_import_mb << 20
        try:
            if int(request.headers.get("content-length") or 0) > cap + (1 << 20):
                return err(413, f"package larger than {s.max_import_mb} MB")
        except ValueError:
            return err(400, "bad Content-Length")
        registry.root.mkdir(parents=True, exist_ok=True)
        # upload lands in the data volume next to the registry (not the RAM-backed /tmp); dot-name => never listed
        fd, tmp = tempfile.mkstemp(prefix=".tmp-upload-", suffix=".zip", dir=registry.root)
        try:
            total = 0
            with os.fdopen(fd, "wb") as f:
                if (request.headers.get("content-type") or "").startswith("multipart/form-data"):
                    form = await request.form(max_files=1, max_fields=4)
                    up = form.get("file")
                    if up is None or not hasattr(up, "read"):
                        return err(400, "multipart upload needs a 'file' field")
                    while b := await up.read(1 << 20):
                        total += len(b)
                        if total > cap:
                            return err(413, f"package larger than {s.max_import_mb} MB")
                        f.write(b)
                else:
                    async for b in request.stream():
                        total += len(b)
                        if total > cap:
                            return err(413, f"package larger than {s.max_import_mb} MB")
                        f.write(b)
            if not total:
                return err(400, "empty upload")
            loop = asyncio.get_running_loop()
            try:   # loader thread: serialised with model loads/removals, never blocks inference
                m = await loop.run_in_executor(loader_pool, lambda: install_model.install(tmp, root=registry.root, replace=replace,
                                                                                          loader=loader, source="api"))
            except PackageError as e:
                return err(409 if "already installed" in str(e) else 422, str(e))
            log.info("model imported via API: %s v%s", m["id"], m.get("version"))
            e = registry.get(m["id"])
            return JSONResponse({"installed": public(e) if e else {"id": PREFIX + m["id"]}}, status_code=201)
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    @app.delete("/api/detect/models/{mid}")
    async def delete_model(mid: str, request: Request):
        if not s.allow_import:
            return err(403, "model removal is disabled on this detector (DETECTOR_ALLOW_IMPORT=0)")
        if not same_origin(request.headers):
            return err(403, "cross-site request refused")
        if mid in BUILTIN:
            return err(400, "built-in COCO models cannot be removed")
        raw = mid[len(PREFIX):] if mid.startswith(PREFIX) else mid
        if not ID_RE.match(raw):
            return err(404, "model not found")
        try:
            await asyncio.get_running_loop().run_in_executor(loader_pool, lambda: install_model.remove(raw, root=registry.root))
        except PackageError:
            return err(404, "model not found")
        log.info("model removed via API: %s", raw)
        return {"removed": PREFIX + raw}

    # ---- remote model updates (official path; requires UPDATE_SERVER_URL, independent of DETECTOR_ALLOW_IMPORT) ----
    @app.get("/api/detect/updates")
    def updates():
        return JSONResponse(updater.view(), headers={"Cache-Control": "no-store"})

    @app.post("/api/detect/updates/check")
    async def updates_check(request: Request):
        if not same_origin(request.headers):
            return err(403, "cross-site request refused")
        if not updater.enabled:
            return err(404, "updates are not enabled on this detector (UPDATE_SERVER_URL)")
        try:
            await updater.check_now()
        except UpdateError as e:
            return err(e.status, e.msg)
        return JSONResponse(updater.view(), headers={"Cache-Control": "no-store"})

    @app.post("/api/detect/updates/{key}/apply")
    async def updates_apply(key: str, request: Request):
        if not same_origin(request.headers):
            return err(403, "cross-site request refused")
        release = None
        raw = await request.body()
        if raw.strip():
            try:
                body = json.loads(raw)
            except ValueError:
                return err(400, "body must be JSON like {\"release\": 3}")
            if not isinstance(body, dict):
                return err(400, "body must be a JSON object")
            release = body.get("release")
        try:
            m = await updater.apply(key, release)
        except UpdateError as e:
            return err(e.status, e.msg)
        except PackageError as e:
            log.warning("update %s rejected by the installer: %s", key, e)
            return err(422, f"the package failed validation and was not installed: {e}")
        e = registry.get(m["id"])
        return JSONResponse({"installed": public(e) if e else {"id": PREFIX + m["id"]}, "updates": updater.view()}, status_code=201)

    @app.websocket("/api/detect/ws")
    async def ws_detect(ws: WebSocket):
        if not same_origin(ws.headers):          # other sites must not drive this detector from the user's browser
            await ws.close(code=1008)
            return
        await ws.accept()
        loop = asyncio.get_running_loop()
        cfg = {"model": "fast", "conf": 0.35, "exclude": frozenset()}
        cur = {"sel": None, "det": None, "entry": None}           # resolved custom model of this connection

        async def custom_det(sel):
            if cur["sel"] == sel and cur["det"] is not None:
                return cur["det"], cur["entry"]
            entry = await loop.run_in_executor(loader_pool, registry.resolve, sel)
            if entry is None:
                return None, None
            try:
                det = await loop.run_in_executor(loader_pool, cache.get, entry)
            except RuntimeError:
                return None, None
            cur.update(sel=sel, det=det, entry=entry)
            return det, entry

        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                text, data = msg.get("text"), msg.get("bytes")
                if text is not None:
                    try:
                        m = json.loads(text)
                    except ValueError:
                        continue
                    if isinstance(m, dict) and m.get("type") == "config":
                        sel = m.get("model")
                        if sel in BUILTIN or is_custom_selector(sel):
                            cfg["model"] = sel
                        if "conf" in m:
                            cfg["conf"] = parse_conf(m["conf"], cfg["conf"])
                        cfg["exclude"] = parse_exclude(m.get("exclude"), cfg["exclude"])
                    continue
                if data is None:
                    continue
                model = cfg["model"]
                if model in BUILTIN:
                    res = await loop.run_in_executor(pool, infer, builtin.get(model), data, cfg["conf"], effective_exclude(model, cfg["exclude"]))
                    if "error" not in res:
                        res = {**res, "model": model}
                    elif res["error"] == "model unavailable":
                        res = {"error": "model loading"}
                else:
                    det, entry = await custom_det(model)
                    if det is None:
                        res = {"error": "custom model unavailable", "model": model}
                    else:
                        res = await loop.run_in_executor(pool, infer, det, data, cfg["conf"], frozenset())
                        if "error" not in res:
                            res = {"w": res["w"], "h": res["h"], "ms": res["ms"], "model": "custom", "model_id": entry["id"],
                                   "classes": len(entry["classes"]), "dets": res["dets"]}
                await ws.send_text(json.dumps(res))
        except WebSocketDisconnect:
            pass  # client went away (tab closed / network drop): not an error

    # ---- Detect UI ----
    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/detect/", status_code=307)

    @app.get("/detect", include_in_schema=False)
    def detect_noslash():
        return RedirectResponse("/detect/", status_code=307)

    @app.middleware("http")
    async def no_cache_ui(request, call_next):
        resp = await call_next(request)
        if request.url.path.startswith("/detect/"):
            resp.headers["Cache-Control"] = "no-cache"      # always revalidate: UI updates must not need a hard reload
        return resp

    if s.web.is_dir():
        app.mount("/detect", StaticFiles(directory=str(s.web), html=True), name="detect-ui")
    else:
        log.warning("UI directory %s missing: /detect/ disabled", s.web)
    return app


app = create_app() if os.environ.get("DETECTOR_NO_AUTOAPP") != "1" else None
