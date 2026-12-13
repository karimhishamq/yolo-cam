"""yolo-cam update server: API only (no UI). The trainer publishes model packages here; detectors poll it for updates.

Detectors only make OUTGOING requests to this server (the company never connects into customer networks); trainer and
detector never talk to each other. Everything is configured by env, so the server can move to the internet (behind an
HTTPS reverse proxy) without code changes.

Auth (shared secrets for now, compared with hmac.compare_digest; header "Authorization: Bearer <key>"):
  UPDATE_PUBLISH_KEY   publisher key (the trainer): publish / list / unpublish / clients
  UPDATE_CLIENT_KEYS   "customerA:key1,customerB:key2" - the customer id is derived from the key, never sent by the client
Routes of an unconfigured role answer 503 (health keeps working). Keys must be >= 16 characters.

  POST   /api/updates/releases                        publisher  multipart: file (zip), key?, notes?, customers?
  GET    /api/updates/releases                        publisher  all keys + releases (newest first) + latest
  DELETE /api/updates/releases/{key}/{release}        publisher  unpublish
  GET    /api/updates/clients                         publisher  last check-in per customer
  POST   /api/updates/check                           client     JSON {detector_version, installed:[{key,release,model_id?,version?}]}
                                                                -> {customer, server_time, check_interval_s, models (offers),
                                                                    releases (all visible releases per installed key), software}
  GET    /api/updates/releases/{key}/{release}/package client    the zip of ANY visible release (rollback too; 404 otherwise)
  POST   /api/updates/submissions                    client     raw zip (application/zip, Content-Length): labelled teaching
                                                                data from a detector -> {submission_id, sha256, bytes, received}
  GET    /api/updates/submissions                    publisher  list of received submissions (meta.json of each)
  GET    /api/updates/submissions/{customer}/{id}/package  publisher  the zip (X-Submission-Sha256); marks it fetched
  DELETE /api/updates/submissions/{customer}/{id}    publisher  delete (the trainer does this after importing it)
  GET    /api/updates/health
Run: python -m uvicorn app.server:app --host 0.0.0.0 --port 8900

TODO(software-updates): offer detector SOFTWARE releases in the check reply ("software", null for now); a separate
updater component on the customer side applies them. TODO(signing): see app/package.py.
"""
import asyncio
import hashlib
import hmac
import logging
import os
import tempfile
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from .package import PackageError, inspect_package
from .submissions import SubmissionError, SubmissionStore, validate_submission
from .store import CUSTOMER_RE, KEY_RE, Conflict, Store, key_slug, now_iso, valid_release

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("update-server")

SERVICE_VERSION = "1.0.0"
MIN_KEY_LEN = 16
MAX_NOTES = 500
MAX_CUSTOMERS = 200
MAX_INSTALLED = 200


@dataclass
class Settings:
    data: Path = Path("/data")
    publish_key: str = ""
    client_keys: dict = field(default_factory=dict)       # key -> customer id
    check_interval_s: int = 21600
    max_package_mb: int = 300
    max_submission_mb: int = 500

    @classmethod
    def from_env(cls) -> "Settings":
        e = os.environ
        return cls(data=Path(e.get("UPDATE_DATA", "/data")), publish_key=(e.get("UPDATE_PUBLISH_KEY") or "").strip(),
                   client_keys=parse_client_keys(e.get("UPDATE_CLIENT_KEYS") or ""),
                   check_interval_s=int(e.get("UPDATE_CHECK_INTERVAL_S") or 21600),
                   max_package_mb=int(e.get("UPDATE_MAX_PACKAGE_MB") or 300),
                   max_submission_mb=int(e.get("UPDATE_MAX_SUBMISSION_MB") or 500))

    def validate(self):
        if self.publish_key and len(self.publish_key) < MIN_KEY_LEN:
            raise ValueError(f"UPDATE_PUBLISH_KEY must be at least {MIN_KEY_LEN} characters")
        for k, c in self.client_keys.items():
            if len(k) < MIN_KEY_LEN:
                raise ValueError(f"UPDATE_CLIENT_KEYS: the key of customer {c!r} must be at least {MIN_KEY_LEN} characters")
            if self.publish_key and hmac.compare_digest(k.encode(), self.publish_key.encode()):
                raise ValueError(f"UPDATE_CLIENT_KEYS: customer {c!r} uses the publisher key")
        if not 10 <= self.check_interval_s <= 7 * 86400:
            raise ValueError("UPDATE_CHECK_INTERVAL_S must be 10..604800")


def parse_client_keys(raw: str) -> dict:
    """"customerA:key1,customerB:key2" -> {key1: customerA, ...}. Raises ValueError on malformed input (config bug)."""
    out, seen = {}, set()
    for part in (p.strip() for p in raw.split(",")):
        if not part:
            continue
        cust, sep, key = part.partition(":")
        cust, key = cust.strip(), key.strip()
        if not sep or not CUSTOMER_RE.match(cust) or not key:
            raise ValueError(f"UPDATE_CLIENT_KEYS: bad entry {cust!r} (expected customer:key, customer = [A-Za-z0-9._-]{{1,40}})")
        if cust in seen or key in out:
            raise ValueError(f"UPDATE_CLIENT_KEYS: duplicate customer or key ({cust!r})")
        seen.add(cust)
        out[key] = cust
    return out


class ApiError(Exception):
    def __init__(self, status, msg, **extra):
        super().__init__(msg)
        self.status, self.msg, self.extra = status, msg, extra


def _bearer(request: Request) -> str:
    h = request.headers.get("authorization") or ""
    return h[7:].strip() if h[:7].lower() == "bearer " else ""


def visible(rel: dict, customer: str) -> bool:
    return not rel.get("customers") or customer in rel["customers"]


def offers(store: Store, customer: str, installed: dict) -> list:
    """Per key visible to `customer`: its latest visible release, if the client lacks the key or has an older release."""
    out = []
    for key in store.keys():
        rels = [r for r in store.releases(key) if visible(r, customer)]
        if not rels:
            continue
        r, have = rels[0], installed.get(key)
        if have is not None and have >= r["release"]:
            continue
        m = r.get("manifest") or {}
        out.append({"key": key, "release": r["release"], "model_id": m.get("id"), "name": m.get("name"), "version": m.get("version"),
                    "classes": m.get("classes"), "imgsz": m.get("imgsz"), "task": m.get("task"), "notes": r.get("notes") or "",
                    "package_bytes": r.get("package_bytes"), "package_sha256": r.get("package_sha256"), "published": r.get("published"),
                    "kind": "new" if have is None else "update", "installed_release": have})
    return out


def release_lists(store: Store, customer: str, installed: dict) -> list:
    """Per key the client has installed (and that is visible to it): every visible release, newest first, so the
    customer can switch to any of them (older = rollback). Unpublished releases are gone from disk, so never offered."""
    out = []
    for key in sorted(installed):
        rels = [r for r in store.releases(key) if visible(r, customer)]
        if not rels:
            continue
        out.append({"key": key, "installed_release": installed[key], "latest": rels[0]["release"],
                    "releases": [{"release": r["release"], "model_id": (r.get("manifest") or {}).get("id"),
                                  "name": (r.get("manifest") or {}).get("name"), "version": (r.get("manifest") or {}).get("version"),
                                  "classes": (r.get("manifest") or {}).get("classes"), "imgsz": (r.get("manifest") or {}).get("imgsz"),
                                  "task": (r.get("manifest") or {}).get("task"),
                                  "published": r.get("published"), "notes": r.get("notes") or "",
                                  "package_bytes": r.get("package_bytes"), "package_sha256": r.get("package_sha256")} for r in rels]})
    return out


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or Settings.from_env()
    s.validate()
    store = Store(s.data)
    subs = SubmissionStore(s.data)

    @asynccontextmanager
    async def lifespan(app):
        store.ensure()
        # multipart uploads spool to disk: keep them in the data volume, not the small RAM-backed /tmp
        tempfile.tempdir = str(store.tmp)
        if not s.publish_key:
            log.warning("UPDATE_PUBLISH_KEY is not set: publisher routes answer 503")
        if not s.client_keys:
            log.warning("UPDATE_CLIENT_KEYS is not set: client routes answer 503")
        log.info("update server ready: %d customer key(s), check interval %d s", len(s.client_keys), s.check_interval_s)
        yield

    app = FastAPI(title="yolo-cam update server", lifespan=lifespan, docs_url="/api/updates/docs", openapi_url="/api/updates/openapi.json")
    app.state.settings, app.state.store, app.state.submissions = s, store, subs

    @app.exception_handler(ApiError)
    async def _api_error(request, e: ApiError):
        headers = {"WWW-Authenticate": "Bearer"} if e.status == 401 else None
        return JSONResponse({"error": e.msg, **e.extra}, status_code=e.status, headers=headers)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request, e):
        return JSONResponse({"error": str(e.detail)}, status_code=e.status_code)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(request, e):
        return JSONResponse({"error": "invalid request"}, status_code=422)

    def publisher(request: Request):
        if not s.publish_key:
            raise ApiError(503, "publishing is not configured on this update server (UPDATE_PUBLISH_KEY)")
        tok = _bearer(request)
        if not tok or not hmac.compare_digest(tok.encode(), s.publish_key.encode()):
            raise ApiError(401, "invalid or missing publisher key")

    def customer_of(request: Request) -> str:
        if not s.client_keys:
            raise ApiError(503, "no customers are configured on this update server (UPDATE_CLIENT_KEYS)")
        tok = _bearer(request).encode()
        found = None
        for key, cust in s.client_keys.items():          # compare against every key: no early exit on a match
            if tok and hmac.compare_digest(tok, key.encode()):
                found = cust
        if found is None:
            raise ApiError(401, "invalid or missing client key")
        return found

    def check_key(key):
        if not isinstance(key, str) or not KEY_RE.match(key):
            raise ApiError(404, "release not found")

    @app.get("/api/updates/health")
    def health():
        return {"ok": True, "service": "yolo-cam-update-server", "version": SERVICE_VERSION,
                "publish_configured": bool(s.publish_key), "customers": len(s.client_keys),
                "submissions": subs.count()}

    # ---------------- publisher ----------------
    @app.post("/api/updates/releases", status_code=201)
    async def publish(request: Request):
        publisher(request)
        cap = s.max_package_mb << 20
        try:
            length = int(request.headers.get("content-length") or -1)
        except ValueError:
            raise ApiError(400, "bad Content-Length")
        if length < 0:
            raise ApiError(411, "Content-Length required")
        if length > cap + (1 << 20):
            raise ApiError(413, f"package larger than {s.max_package_mb} MB")
        if not (request.headers.get("content-type") or "").startswith("multipart/form-data"):
            raise ApiError(415, "send multipart/form-data with a 'file' field")
        form = await request.form(max_files=1, max_fields=8)
        try:
            up = form.get("file")
            if up is None or not hasattr(up, "read"):
                raise ApiError(400, "multipart upload needs a 'file' field")
            notes = str(form.get("notes") or "").strip()
            if len(notes) > MAX_NOTES:
                raise ApiError(422, f"notes must be at most {MAX_NOTES} characters")
            customers = []
            for c in str(form.get("customers") or "").split(","):
                c = c.strip()
                if not c:
                    continue
                if not CUSTOMER_RE.match(c):
                    raise ApiError(422, f"bad customer id {c!r} (allowed: [A-Za-z0-9._-], max 40)")
                if c not in customers:
                    customers.append(c)
            if len(customers) > MAX_CUSTOMERS:
                raise ApiError(422, f"at most {MAX_CUSTOMERS} customers per release")
            key_in = str(form.get("key") or "").strip()
            if key_in and not KEY_RE.match(key_in):
                raise ApiError(422, "key must be 1-40 characters of a-z, 0-9 and '-', starting with a letter or digit")
            store.ensure()
            fd, tmp = tempfile.mkstemp(prefix="upload-", suffix=".zip", dir=store.tmp)
            try:
                h, total = hashlib.sha256(), 0
                with os.fdopen(fd, "wb") as f:
                    while b := await up.read(1 << 20):
                        total += len(b)
                        if total > cap:
                            raise ApiError(413, f"package larger than {s.max_package_mb} MB")
                        h.update(b)
                        f.write(b)
                if not total:
                    raise ApiError(400, "empty upload")
                try:
                    man = await run_in_threadpool(inspect_package, tmp)
                except PackageError as e:
                    raise ApiError(422, str(e))
                key = key_in or key_slug(man["name"])
                try:
                    rel = await run_in_threadpool(store.publish, Path(tmp), man, key, notes, customers, h.hexdigest(), total)
                except Conflict as e:
                    raise ApiError(409, str(e))
            finally:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        finally:
            await form.close()
        unknown = [c for c in customers if c not in s.client_keys.values()]
        log.info("published %s release %d (%s v%s, %d bytes, customers=%s)", key, rel["release"], man["id"], man["version"], total, customers or "all")
        return JSONResponse({**rel, "warnings": [f"unknown customer(s): {', '.join(unknown)}"] if unknown else []}, status_code=201)

    @app.get("/api/updates/releases")
    def list_releases(request: Request):
        publisher(request)
        keys = []
        for k in store.keys():
            rels = store.releases(k)
            if rels:
                keys.append({"key": k, "latest": rels[0]["release"], "releases": rels})
        return {"keys": keys, "customers": sorted(set(s.client_keys.values()))}

    @app.delete("/api/updates/releases/{key}/{release}")
    def unpublish(key: str, release: int, request: Request):
        publisher(request)
        check_key(key)
        if not valid_release(release) or not store.delete(key, release):
            raise ApiError(404, "release not found")
        log.info("unpublished %s release %d", key, release)
        return {"deleted": {"key": key, "release": release}}

    @app.get("/api/updates/clients")
    def clients(request: Request):
        publisher(request)
        seen = {c["customer"]: c for c in store.clients()}
        out = []
        for cust in sorted(set(s.client_keys.values()) | set(seen)):
            c = seen.get(cust) or {"customer": cust, "last_seen": None, "detector_version": None, "installed": [], "ip": None, "checks": 0}
            out.append({**c, "configured": cust in s.client_keys.values()})
        return {"clients": out}

    # ---------------- client (detector) ----------------
    @app.post("/api/updates/check")
    async def check(request: Request):
        customer = customer_of(request)
        try:
            body = await request.json()
        except ValueError:
            body = None
        if body is None:
            body = {}
        if not isinstance(body, dict):
            raise ApiError(422, "body must be a JSON object")
        dv = body.get("detector_version")
        dv = str(dv)[:40] if isinstance(dv, (str, int, float)) else None
        installed_in = body.get("installed") or []
        if not isinstance(installed_in, list) or len(installed_in) > MAX_INSTALLED:
            raise ApiError(422, f"'installed' must be a list of at most {MAX_INSTALLED} entries")
        installed, report = {}, []
        for it in installed_in:
            if not isinstance(it, dict) or not isinstance(it.get("key"), str) or not KEY_RE.match(it["key"]) or not valid_release(it.get("release")):
                continue                                  # ignore junk, keep the rest
            installed[it["key"]] = max(installed.get(it["key"], 0), it["release"])
            report.append({"key": it["key"], "release": it["release"],
                           "model_id": str(it.get("model_id"))[:80] if it.get("model_id") is not None else None,
                           "version": str(it.get("version"))[:40] if it.get("version") is not None else None})
        # TODO(proxy): behind a reverse proxy request.client is the proxy; trust X-Forwarded-For only from it (uvicorn --forwarded-allow-ips)
        ip = request.client.host if request.client else None
        await run_in_threadpool(store.record_checkin, customer, {"last_seen": now_iso(), "detector_version": dv, "installed": report, "ip": ip})
        models = await run_in_threadpool(offers, store, customer, installed)
        versions = await run_in_threadpool(release_lists, store, customer, installed)
        return {"customer": customer, "server_time": now_iso(), "check_interval_s": s.check_interval_s, "models": models,
                "releases": versions, "software": None}                       # TODO(software-updates): detector software release offer

    @app.get("/api/updates/releases/{key}/{release}/package")
    def package(key: str, release: int, request: Request):
        customer = customer_of(request)
        check_key(key)
        rel = store.get(key, release)
        if rel is None or not visible(rel, customer):
            raise ApiError(404, "release not found")
        return FileResponse(store.package_path(key, release), media_type="application/zip",
                            filename=f"yolo-cam-{key}-r{release}.zip",
                            headers={"X-Package-Sha256": rel["package_sha256"], "Cache-Control": "no-store"})

    # ---------------- submissions (labelled teaching data: detector -> company) ----------------
    @app.post("/api/updates/submissions", status_code=201)
    async def submit(request: Request):
        customer = customer_of(request)
        cap = s.max_submission_mb << 20
        try:
            length = int(request.headers.get("content-length") or -1)
        except ValueError:
            raise ApiError(400, "bad Content-Length")
        if length < 0:
            raise ApiError(411, "Content-Length required")
        if length > cap:
            raise ApiError(413, f"submission larger than {s.max_submission_mb} MB")
        if (request.headers.get("content-type") or "").split(";")[0].strip().lower() != "application/zip":
            raise ApiError(415, "send the submission zip as application/zip")
        store.ensure()
        fd, tmp = tempfile.mkstemp(prefix="submission-", suffix=".zip", dir=store.tmp)
        try:
            h, total = hashlib.sha256(), 0
            with os.fdopen(fd, "wb") as f:
                async for b in request.stream():
                    total += len(b)
                    if total > cap:
                        raise ApiError(413, f"submission larger than {s.max_submission_mb} MB")
                    h.update(b)
                    f.write(b)
            if not total:
                raise ApiError(400, "empty upload")
            try:
                sub = await run_in_threadpool(validate_submission, tmp, cap)
            except SubmissionError as e:
                raise ApiError(422, f"invalid submission: {e}")
            sha = h.hexdigest()
            meta, dup = await run_in_threadpool(subs.add, Path(tmp), customer, sub, sha, total)
            if dup is not None:
                cust, old = dup
                if cust == customer:
                    raise ApiError(409, "this submission was already received", submission_id=sub["submission_id"], sha256=old.get("sha256"))
                raise ApiError(409, "submission id already in use")
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        log.info("submission %s from %s: %r, %d frames, %d bytes", meta["submission_id"], customer, meta["object"]["name"],
                 meta["counts"].get("frames", 0), total)
        return JSONResponse({"submission_id": meta["submission_id"], "sha256": meta["sha256"], "bytes": meta["bytes"],
                             "received": meta["received"], "customer": customer}, status_code=201)

    @app.get("/api/updates/submissions")
    def list_submissions(request: Request):
        publisher(request)
        return {"submissions": subs.list()}

    @app.get("/api/updates/submissions/{customer}/{sid}/package")
    def submission_package(customer: str, sid: str, request: Request):
        publisher(request)
        meta = subs.get(customer, sid)
        if meta is None:
            raise ApiError(404, "submission not found")
        subs.mark_fetched(customer, sid)
        return FileResponse(subs.zip_path(customer, sid), media_type="application/zip", filename=f"submission-{sid}.zip",
                            headers={"X-Submission-Sha256": meta["sha256"], "Cache-Control": "no-store"})

    @app.delete("/api/updates/submissions/{customer}/{sid}")
    def delete_submission(customer: str, sid: str, request: Request):
        publisher(request)
        if not subs.delete(customer, sid):
            raise ApiError(404, "submission not found")
        log.info("submission %s of %s deleted", sid, customer)
        return {"deleted": {"customer": customer, "submission_id": sid}}

    return app


app = create_app() if os.environ.get("UPDATE_NO_AUTOAPP") != "1" else None
