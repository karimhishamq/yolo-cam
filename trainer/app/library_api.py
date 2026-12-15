"""REST routes of the background photo library (Backgrounds tab). Light: never imports torch/ultralytics.

  GET  /api/train/library                       {counts: {pending, approved, rejected, filtered, unchecked}, bytes, active_job}
  GET  /api/train/library/photos?state=&page=&per_page=   {photos: [record + thumb/photo urls], total, page, pages, per_page}
  GET  /api/train/library/photos/{id}/thumb.jpg | photo.jpg      (cacheable: a photo id never changes content)
  POST /api/train/library/review {ids: [...], state: pending|approved|rejected}  -> {changed, skipped, missing, counts}
  POST /api/train/library/fetch  {count: 1..3000 (1000)}  -> 201 job (type "library"); 409 while another job runs
  POST /api/train/library/reject-filtered                 -> {rejected: n, counts}
POSTs fall under the app's same-origin rule (main.refuse_cross_site)."""
from typing import Literal, Optional

from fastapi import Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import resources
from .jobs import Busy
from .library import ID_RE, STATES, Library, LibraryError
from .store import dir_bytes

P = "/api/train/library"
IMG_CACHE = {"Cache-Control": "private, max-age=86400"}


class ReviewReq(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=500)
    state: Literal["pending", "approved", "rejected"]


class FetchReq(BaseModel):
    count: int = Field(1000, ge=1, le=3000)


def register(app, cfg, jm):
    lib = Library(cfg.data)
    app.state.library = lib

    def err(code, msg, **extra):
        return JSONResponse({"error": msg, **extra}, status_code=code)

    def active_fetch():
        a = jm.active_id()
        return a if a and jm.get(a)["type"] == "library" else None

    @app.exception_handler(LibraryError)
    async def _lib_err(request, e: LibraryError):
        return JSONResponse({"error": e.msg}, status_code=e.code)

    @app.get(P)
    def summary():
        return {"counts": lib.counts(), "bytes": dir_bytes(lib.root), "active_job": active_fetch()}

    @app.get(P + "/photos")
    def photos(state: Optional[str] = None, page: int = Query(0, ge=0, le=100000), per_page: int = Query(60, ge=1, le=200)):
        if state not in (None, "", "all") and state not in STATES:
            return err(422, "state must be one of all, " + ", ".join(STATES))
        r = lib.list(state, page, per_page)
        for x in r["photos"]:
            has = x.get("state") != "rejected"
            x["thumb"] = f"{P}/photos/{x['id']}/thumb.jpg" if has else None
            x["photo"] = f"{P}/photos/{x['id']}/photo.jpg" if has else None
        return r

    def _file(pid, kind):
        if not ID_RE.match(pid):
            return err(404, "photo not found")
        p = lib.thumb_path(pid) if kind == "thumb" else lib.photo_path(pid)
        if not p.is_file():
            return err(404, "photo not found")
        return FileResponse(p, media_type="image/jpeg", headers=IMG_CACHE)

    @app.get(P + "/photos/{pid}/thumb.jpg")
    def thumb(pid: str):
        return _file(pid, "thumb")

    @app.get(P + "/photos/{pid}/photo.jpg")
    def photo(pid: str):
        return _file(pid, "photo")

    @app.post(P + "/review")
    def review(req: ReviewReq):
        ids = [i for i in req.ids if isinstance(i, str) and ID_RE.match(i)]
        r = lib.review(ids, req.state)
        return {**r, "counts": lib.counts()}

    @app.post(P + "/reject-filtered")
    def reject_filtered():
        return {"rejected": lib.reject_filtered(), "counts": lib.counts()}

    @app.post(P + "/fetch", status_code=201)
    def fetch(req: FetchReq):
        disk = resources.free_disk_mb(cfg.data)
        if disk < cfg.min_free_disk_mb:
            return err(409, f"Only {disk:.0f} MB free disk in /data (need >= {cfg.min_free_disk_mb} MB).")
        try:
            return jm.start("library", {"count": req.count, "name": f"{req.count} photos"})
        except Busy as e:
            return err(409, str(e), active_job=e.job_id)
