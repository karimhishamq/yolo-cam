"""Remote model updates (client side). The detector only makes OUTGOING requests to the update server:

  POST {UPDATE_SERVER_URL}/api/updates/check                      "anything new for me?" (at startup, then periodically)
  GET  {UPDATE_SERVER_URL}/api/updates/releases/{key}/{n}/package  download one release (latest = update, older = rollback)
with "Authorization: Bearer {UPDATE_CLIENT_KEY}". Nothing is installed automatically: the customer presses "Update now"
(or "Switch to this version") in the Detect UI.

Model identity: the publisher gives every model line a stable KEY ("pen-mouse"); each publish of that line gets the next
RELEASE number. A retrained model has a new manifest id, but the same key, so the detector knows release 3 replaces
release 2. Models installed through this client record {key, release, rollback_from?} in their install.json; manual
imports (no key) are never touched by updates.

Apply = download to a temp file in the data volume (streamed, size-capped) -> verify package_sha256 from the offer ->
the normal validated atomic install_model.install() -> only then remove the other installed model(s) of the same key.
If anything fails, the installed release stays untouched. Switching versions needs the update server: packages are
downloaded again (no local copies of old releases are kept).

The same check also carries the detector SOFTWARE versions (reply field "software"); the request reports the detector's
base id and running version. They are handed to app/software.py (System updates tab, applied through the launcher).

TODO(signing): verify the model package signature (install_model.validate_package) before installing.
"""
import asyncio
import hashlib
import logging
import os
import re
import tempfile
import time

import httpx

from . import DETECTOR_VERSION

log = logging.getLogger("detector")
KEY_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
MIN_INTERVAL_S = 10            # sane floor for UPDATE_CHECK_S / the server's check_interval_s (10 s is for testing)
RETRY_S = 300                  # after a failed check, try again within 5 minutes
OFFER_FIELDS = ("key", "release", "model_id", "name", "version", "classes", "imgsz", "task", "notes", "package_bytes",
                "package_sha256", "published", "kind", "installed_release")
RELEASE_FIELDS = ("release", "model_id", "name", "version", "classes", "imgsz", "task", "published", "notes", "package_bytes",
                  "package_sha256")


class UpdateError(Exception):
    def __init__(self, status, msg):
        super().__init__(msg)
        self.status, self.msg = status, msg


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z"


def _int(v):
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 1 else None


def _clean_release(r, fields):
    """Keep a server-sent release only if key/release/sha are well-formed (the server is not trusted blindly)."""
    if not isinstance(r, dict) or _int(r.get("release")) is None or not SHA_RE.match(str(r.get("package_sha256") or "")):
        return None
    if r.get("package_bytes") is not None and _int(r.get("package_bytes")) is None:
        return None
    out = {k: r.get(k) for k in fields}
    out["notes"] = str(out.get("notes") or "")[:500]
    return out


class Updater:
    def __init__(self, url, client_key, registry, install, remove, check_s=21600, max_mb=300, min_manual_s=5.0,
                 start_delay_s=3.0, transport=None, software=None):
        """install(path, extra) / remove(model_id): async callables (the server runs them on its loader thread).
        software: app.software.SoftwareManager (report() is added to every check, ingest() gets the reply's "software")."""
        self.url = (url or "").strip().rstrip("/")
        self.enabled = bool(self.url)
        self.client_key = (client_key or "").strip()
        self.registry, self._install, self._remove = registry, install, remove
        self.check_s = max(MIN_INTERVAL_S, int(check_s or 21600))
        self.max_bytes = int(max_mb) << 20
        self.min_manual_s, self.start_delay_s, self.transport = min_manual_s, start_delay_s, transport
        self.server_interval = None
        self.last_check = None            # ISO time of the last successful check
        self.last_attempt = 0.0           # monotonic
        self.last_manual = float("-inf")  # monotonic time of the last "check now"
        self.last_error = None
        self.available = []               # offers ("new" / "update") from the last check
        self.release_lists = {}           # key -> {"latest", "releases": [...]} for installed keys
        self.customer = None
        self.applying = None              # {"key", "release"} while an apply runs
        self.software = software
        self._check_lock = asyncio.Lock()
        self._apply_lock = asyncio.Lock()
        self.config_error = None
        if self.enabled and not self.url.startswith(("http://", "https://")):
            self.config_error = "UPDATE_SERVER_URL must start with http:// or https://"
        elif self.enabled and not self.client_key:
            self.config_error = "UPDATE_CLIENT_KEY is not set"

    # ---- helpers ----
    def _client(self, timeout=20.0):
        return httpx.AsyncClient(transport=self.transport, timeout=httpx.Timeout(timeout, connect=5.0), follow_redirects=False,
                                 headers={"Authorization": f"Bearer {self.client_key}",
                                          "User-Agent": f"yolo-cam-detector/{DETECTOR_VERSION}"})

    def interval(self) -> int:
        return max(MIN_INTERVAL_S, int(self.server_interval or self.check_s))

    def managed(self) -> list:
        """Installed models that came from the update server (have a key), newest install first."""
        return [e for e in self.registry.list() if isinstance(e.get("key"), str) and _int(e.get("release"))]

    def installed_report(self) -> list:
        return [{"key": e["key"], "release": e["release"], "model_id": e["id"], "version": e.get("version")} for e in self.managed()]

    @staticmethod
    def _http_error(r) -> str:
        try:
            msg = r.json().get("error")
        except Exception:  # noqa: BLE001
            msg = None
        if r.status_code == 401:
            return "the update server refused this detector's key (UPDATE_CLIENT_KEY)"
        return f"update server answered HTTP {r.status_code}" + (f": {msg}" if msg else "")

    # ---- check ----
    async def check(self) -> bool:
        """Ask the server what is available. Never raises; errors end up in last_error."""
        if not self.enabled:
            return False
        async with self._check_lock:
            self.last_attempt = time.monotonic()
            if self.config_error:
                self.last_error = self.config_error
                return False
            try:
                async with self._client() as c:
                    r = await c.post(self.url + "/api/updates/check",
                                     json={"detector_version": DETECTOR_VERSION, "installed": self.installed_report(),
                                           **(self.software.report() if self.software else {})})
                if r.status_code != 200:
                    raise UpdateError(502, self._http_error(r))
                body = r.json()
                if not isinstance(body, dict):
                    raise UpdateError(502, "update server sent an invalid reply")
                offers = [o for o in (_clean_release(x, OFFER_FIELDS) for x in (body.get("models") or [])) if o and KEY_RE.match(str(o["key"] or ""))]
                lists = {}
                for x in body.get("releases") or []:
                    if isinstance(x, dict) and KEY_RE.match(str(x.get("key") or "")):
                        rels = [r for r in (_clean_release(y, RELEASE_FIELDS) for y in (x.get("releases") or [])) if r]
                        lists[x["key"]] = {"latest": _int(x.get("latest")), "releases": rels}
                si = body.get("check_interval_s")
                self.server_interval = si if _int(si) else None
                self.available, self.release_lists, self.customer = offers, lists, body.get("customer")
                if self.software:
                    self.software.ingest(body.get("software"))
                self.last_check, self.last_error = now_iso(), None
                return True
            except UpdateError as e:
                self.last_error = e.msg
            except httpx.HTTPError as e:
                self.last_error = f"update server unreachable: {type(e).__name__}: {e}".rstrip(": ")
            except ValueError:
                self.last_error = "update server sent an invalid reply"
            except Exception as e:  # noqa: BLE001 - the loop must never die
                log.exception("update check failed")
                self.last_error = f"update check failed: {e}"
            log.warning("update check failed: %s", self.last_error)
            return False

    async def check_now(self) -> bool:
        if time.monotonic() - self.last_manual < self.min_manual_s:      # only manual checks are rate-limited
            raise UpdateError(429, "checked moments ago - try again in a few seconds")
        self.last_manual = time.monotonic()
        return await self.check()

    async def run(self):
        """Background loop (server lifespan): check shortly after startup, then every interval."""
        await asyncio.sleep(self.start_delay_s)
        while True:
            ok = await self.check()
            await asyncio.sleep(self.interval() if ok else min(self.interval(), RETRY_S))

    # ---- view for GET /api/detect/updates ----
    def view(self) -> dict:
        managed = self.managed()
        models = []
        seen = set()
        for e in managed:
            if e["key"] in seen:
                continue
            seen.add(e["key"])
            lst = self.release_lists.get(e["key"]) or {"latest": None, "releases": []}
            models.append({"key": e["key"], "id": "custom:" + e["id"], "model_id": e["id"], "name": e.get("name"), "version": e.get("version"),
                           "installed_release": e["release"], "rollback_from": e.get("rollback_from"), "latest": lst["latest"],
                           "releases": [{**r, "installed": r["release"] == e["release"]} for r in lst["releases"]]})
        rolled = {m["key"] for m in models if m["rollback_from"]}
        return {"enabled": self.enabled, "detector_version": DETECTOR_VERSION, "last_check": self.last_check, "last_error": self.last_error,
                "check_interval_s": self.interval() if self.enabled else None, "applying": self.applying,
                "available": [{**o, "rolled_back": o["key"] in rolled} for o in self.available] if self.enabled else [],
                "models": models if self.enabled else []}

    # ---- apply (update / rollback) ----
    def _target(self, key, release):
        """The release to install: an offer (default = latest offered) or any release of an installed key's list."""
        cands = [o for o in self.available if o["key"] == key]
        cands += [{**r, "key": key} for r in (self.release_lists.get(key) or {}).get("releases", [])]
        if release is None:
            offer = next((o for o in self.available if o["key"] == key), None)
            if offer is None:
                raise UpdateError(404, f"no update is available for {key!r}")
            return offer
        hit = next((c for c in cands if c["release"] == release), None)
        if hit is None:
            raise UpdateError(404, f"release {release} of {key!r} is not offered to this detector")
        return hit

    async def apply(self, key, release=None) -> dict:
        if not self.enabled:
            raise UpdateError(404, "updates are not enabled on this detector (UPDATE_SERVER_URL)")
        if self.config_error:
            raise UpdateError(503, self.config_error)
        if not isinstance(key, str) or not KEY_RE.match(key):
            raise UpdateError(404, "unknown model key")
        if release is not None and _int(release) is None:
            raise UpdateError(422, "release must be a positive integer")
        if self._apply_lock.locked():
            raise UpdateError(409, "another update is being installed - wait for it to finish")
        async with self._apply_lock:
            target = self._target(key, release)
            current = [e for e in self.managed() if e["key"] == key]
            cur_rel = current[0]["release"] if current else None
            if cur_rel == target["release"] and len(current) == 1:
                raise UpdateError(409, f"release {cur_rel} of {key!r} is already installed")
            size = target.get("package_bytes")
            if size and size > self.max_bytes:
                raise UpdateError(413, f"package is larger than this detector accepts ({self.max_bytes >> 20} MB)")
            self.applying = {"key": key, "release": target["release"]}
            try:
                return await self._apply(key, target, current, cur_rel)
            finally:
                self.applying = None

    async def _apply(self, key, target, current, cur_rel):
        n = target["release"]
        root = self.registry.root
        root.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".tmp-update-", suffix=".zip", dir=root)   # data volume, never listed
        try:
            h, total = hashlib.sha256(), 0
            try:
                with os.fdopen(fd, "wb") as f:
                    async with self._client(timeout=60.0) as c:
                        async with c.stream("GET", f"{self.url}/api/updates/releases/{key}/{n}/package") as r:
                            if r.status_code != 200:
                                await r.aread()
                                if r.status_code == 404:
                                    asyncio.get_running_loop().create_task(self.check())    # it was unpublished: refresh
                                    raise UpdateError(404, f"release {n} of {key!r} is no longer available on the update server")
                                raise UpdateError(502, self._http_error(r))
                            async for b in r.aiter_bytes(1 << 20):
                                total += len(b)
                                if total > self.max_bytes or (target.get("package_bytes") and total > target["package_bytes"]):
                                    raise UpdateError(422, "download is larger than announced - refused")
                                h.update(b)
                                f.write(b)
            except httpx.HTTPError as e:
                raise UpdateError(502, f"download failed (update server unreachable?): {type(e).__name__}") from None
            if h.hexdigest() != target["package_sha256"] or (target.get("package_bytes") and total != target["package_bytes"]):
                raise UpdateError(422, "downloaded package does not match the published checksum - nothing was installed")
            extra = {"key": key, "release": n}
            if cur_rel is not None:
                extra["previous_release"] = cur_rel
                if n < cur_rel:
                    extra["rollback_from"] = cur_rel
            m = await self._install(tmp, extra)            # PackageError propagates (422 in the server)
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass
        # the new release is fully installed: only now remove the other install(s) of this key
        for e in current:
            if e["id"] != m["id"]:
                try:
                    await self._remove(e["id"])
                except Exception as ex:  # noqa: BLE001 - leftovers are harmless; log and continue
                    log.warning("could not remove %s after installing %s release %d: %s", e["id"], key, n, ex)
        log.info("model %s release %d installed via update (%s v%s)%s", key, n, m["id"], m.get("version"),
                 f", rollback from release {cur_rel}" if cur_rel and n < cur_rel else "")
        await self.check()                                  # refresh offers / release lists (best effort)
        return m
