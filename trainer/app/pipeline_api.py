"""REST routes for objects received from customers (read-only + delete), dataset build and storage.
Objects arrive through the update server (app.submissions); recording, frame selection and SAM labelling happen in the
detector ("Teach a new object"). Light: never imports torch/ultralytics."""
import time
from typing import Literal, Optional

import cv2
import numpy as np
from fastapi import Query, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from . import resources
from .jobs import Busy
from .store import Store, StoreError, check_id, dir_bytes
from .util import read_json, slug


class BuildReq(BaseModel):
    object_ids: list[str] = Field(min_length=1, max_length=5)
    name: Optional[str] = Field(None, max_length=60)
    imgsz: Optional[int] = Field(None, ge=224, le=1280)
    imgsz_hint: Optional[int] = Field(None, ge=224, le=1280)
    augmentation: Optional[dict] = None
    val_policy: Literal["val_sessions", "time_blocks"] = "val_sessions"
    test_split: Optional[bool] = True          # held-out test frames (V6); null -> default (on)
    seed: Optional[int] = None


def register(app, cfg, jm, store: Store):
    def err(code, msg, **extra):
        return JSONResponse({"error": msg, **extra}, status_code=code)

    @app.exception_handler(StoreError)
    async def _store_err(request: Request, e: StoreError):
        return JSONResponse({"error": e.msg, **e.extra}, status_code=e.code)

    P = "/api/train"

    def job_uses(oid=None, sid=None, did=None):
        a = jm.active_id()
        if not a:
            return None
        pr = jm.get(a)["params"]
        if oid and (pr.get("object_id") == oid or oid in pr.get("object_ids", [])) and (not sid or pr.get("session_id") in (None, sid)):
            return a
        if did and pr.get("dataset_id") == did:
            return a
        return None

    def start(jtype, params):
        try:
            return jm.start(jtype, params)
        except Busy as e:
            raise StoreError(409, str(e), active_job=e.job_id)

    # ---------------- objects (received from customers; read-only + delete) ----------------
    @app.get(P + "/objects")
    def list_objects():
        return {"objects": store.list_objects()}

    @app.get(P + "/objects/{oid}")
    def get_object(oid: str):
        return store.object_detail(oid)

    @app.delete(P + "/objects/{oid}")
    def delete_object(oid: str):
        store.odir(oid)
        j = job_uses(oid=oid)
        if j:
            return err(409, "object is used by a running job", active_job=j)
        store.delete_object(oid)
        return {"deleted": oid}

    @app.get(P + "/objects/{oid}/sessions/{sid}")
    def get_session(oid: str, sid: str):
        return store.session_status(oid, sid)

    @app.get(P + "/objects/{oid}/sessions/{sid}/frames/{name}")
    def get_frame(oid: str, sid: str, name: str):
        fid = name[:-4] if name.endswith(".jpg") else name
        return FileResponse(store.frame_path(oid, sid, fid, "selected"), media_type="image/jpeg")

    @app.get(P + "/objects/{oid}/sessions/{sid}/thumbs/{name}")
    def get_thumb(oid: str, sid: str, name: str):
        fid = name[:-4] if name.endswith(".jpg") else name
        return FileResponse(store.frame_path(oid, sid, fid, "thumb"), media_type="image/jpeg")

    @app.get(P + "/objects/{oid}/sessions/{sid}/preview/{name}")
    def preview(oid: str, sid: str, name: str, w: int = Query(480, ge=64, le=1280)):
        fid = name[:-4] if name.endswith(".jpg") else name
        path = store.frame_path(oid, sid, fid, "selected")
        img = cv2.imread(str(path))
        lab = None
        try:
            lab = store.label(oid, sid, fid)
        except StoreError:
            pass
        s = min(1.0, w / img.shape[1])
        if s < 1:
            img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        if lab and lab.get("polygon"):
            pts = (np.asarray(lab["polygon"]) * s).round().astype(np.int32)
            col = (0, 0, 255) if lab["status"] == "rejected" else (60, 220, 60) if lab["status"] == "accepted" else (0, 220, 255)
            ov = img.copy()
            cv2.fillPoly(ov, [pts], col)
            img = cv2.addWeighted(ov, 0.35, img, 0.65, 0)
            cv2.polylines(img, [pts], True, col, 2)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-cache"})

    # ---------------- labels ----------------
    @app.get(P + "/objects/{oid}/sessions/{sid}/labels")
    def get_labels(oid: str, sid: str, polygons: int = Query(0)):
        labs = store.labels(oid, sid)
        out = []
        for l in labs:
            row = {"fid": l["fid"], "status": l["status"], "flags": l["flags"], "area": l["area"], "bbox": l["bbox"],
                   "seed": l.get("seed", False), "score": l.get("score"),
                   "thumb": f"{P}/objects/{oid}/sessions/{sid}/thumbs/{l['fid']}.jpg",
                   "preview": f"{P}/objects/{oid}/sessions/{sid}/preview/{l['fid']}.jpg"}
            if polygons:
                row["polygon"] = l["polygon"]
            out.append(row)
        summary = {"total": len(out)}
        for k in ("auto", "accepted", "rejected"):
            summary[k] = sum(1 for l in out if l["status"] == k)
        fc = {}
        for l in out:
            for f in l["flags"]:
                fc[f] = fc.get(f, 0) + 1
        summary["flagged"] = sum(1 for l in out if l["flags"])
        summary["flag_counts"] = fc
        return {"labels": out, "summary": summary}

    # ---------------- datasets ----------------
    @app.post(P + "/datasets/build", status_code=201)
    def build(req: BuildReq):
        for oid in req.object_ids:
            store.odir(oid)
        disk = resources.free_disk_mb(cfg.data)
        if disk < cfg.min_free_disk_mb:
            return err(409, f"Only {disk:.0f} MB free disk in /data (need >= {cfg.min_free_disk_mb} MB).")
        name = req.name or "-".join(store.odir(o).name.rsplit("-", 1)[0] for o in req.object_ids)
        did = f"d{time.strftime('%Y%m%d-%H%M%S')}-{slug(name)}"
        params = {"object_ids": req.object_ids, "name": name, "dataset_id": did, "imgsz": req.imgsz or req.imgsz_hint or 480,
                  "augmentation": req.augmentation or {}, "val_policy": req.val_policy,
                  "test_split": req.test_split is not False, "seed": req.seed}
        return start("dataset", params)

    @app.get(P + "/datasets/{did}")
    def dataset_info(did: str):
        check_id(did, "dataset")
        b = read_json(cfg.datasets / did / "build.json")
        if b is None:
            raise StoreError(404, "dataset not found")
        return b

    @app.get(P + "/datasets/{did}/contact.jpg")
    def contact(did: str):
        check_id(did, "dataset")
        p = cfg.datasets / did / "contact.jpg"
        if not p.is_file():
            raise StoreError(404, "no contact sheet")
        return FileResponse(p, media_type="image/jpeg")

    @app.delete(P + "/datasets/{did}")
    def delete_dataset(did: str):
        import shutil
        check_id(did, "dataset")
        d = cfg.datasets / did
        if not d.is_dir():
            raise StoreError(404, "dataset not found")
        j = job_uses(did=did)
        if j:
            return err(409, "dataset is used by a running job", active_job=j)
        shutil.rmtree(d)
        return {"deleted": did}

    # ---------------- housekeeping ----------------
    @app.get(P + "/storage")
    def storage():
        ds = [{"id": d.name, "bytes": dir_bytes(d)} for d in sorted(cfg.datasets.iterdir()) if d.is_dir() and not d.name.startswith(".")] if cfg.datasets.exists() else []
        return {"free_disk_mb": round(resources.free_disk_mb(cfg.data)), "objects": store.usage(), "datasets": ds,
                "models_bytes": dir_bytes(cfg.models), "jobs_bytes": dir_bytes(cfg.jobs),
                "library_bytes": dir_bytes(cfg.data / "library")}
