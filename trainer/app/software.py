"""Trainer SOFTWARE updates (the "System updates" tab). The same mechanism as the detector's (detector/app/software.py):
a trainer version is a signed code package (app/ + web/ only, kind "trainer", see launcher/swpkg.py) published on the
update server; this module lists the published trainer versions, downloads + verifies + stages a chosen one and asks the
LAUNCHER (the container's main process, `python -m launcher --module trainer`) to switch. The launcher stops this process,
starts the target, watches /api/train/health and rolls back by itself if it does not come up. This process never writes
state.json (the launcher's), only request.json.

Differences to the detector:
  - trainer versions are company-internal: listed (GET /api/updates/trainer-software) and downloaded
    (GET /api/updates/trainer-software/<V>/package) with the PUBLISHER key (UPDATE_PUBLISH_KEY), never with client keys
  - own poll loop (TRAINER_SOFTWARE_CHECK_S, default 3600 s; 0 = only the "Check for updates" button)
  - switching is BLOCKED while a trainer job runs (dataset build, training, benchmark): a running job is never killed by a
    version switch. While a switch is being prepared / in progress, no new job can start (JobManager.start_guard).

Requirements (else `enabled` is false and `reason` says why; the running and built-in versions are still shown):
  - started by the launcher (env TRAINER_LAUNCHER=1)
  - TRAINER_SOFTWARE_PUBKEY: the company's ed25519 public key (base64, raw 32 bytes; the same key pair as the detector's)
  - the image's base id (TRAINER_BASE, baked into the image at build time)
Switching to the built-in version or to a version already installed in /data/software/versions works without the update
server; installing a new one needs it (UPDATE_SERVER_URL + UPDATE_PUBLISH_KEY). At most `keep` (5) installed versions are
kept; older ones are pruned (never the running, current, previous, pending or target one).
"""
import hashlib
import logging
import os
import re
import tempfile
import threading

import httpx

from . import TRAINER_VERSION, publish
from .util import now_iso

log = logging.getLogger("trainer")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
BUILTIN = "builtin"
NEEDS_NEW_INSTALL = "needs a new trainer installation (built for other libraries)"

try:                                    # the launcher package is part of the image (PYTHONPATH set by the launcher)
    from launcher import swpkg
except ImportError:                     # pragma: no cover - only when run outside the image without the launcher
    swpkg = None


class SoftwareUpdateError(Exception):
    def __init__(self, status, msg):
        super().__init__(msg)
        self.status, self.msg = status, msg


def _vkey(v):
    return swpkg.version_key(v) if swpkg else (-1,)


def clean_offer(o):
    """Keep a server-sent entry only if it is well-formed (the server is not trusted blindly)."""
    if not isinstance(o, dict) or swpkg is None or swpkg.parse_version(o.get("version")) is None:
        return None
    if o.get("kind", "trainer") != "trainer":
        return None
    if not SHA_RE.match(str(o.get("package_sha256") or "")):
        return None
    pb = o.get("package_bytes")
    if not isinstance(pb, int) or isinstance(pb, bool) or pb < 1:
        return None
    rb = o.get("requires_base")
    return {"version": o["version"], "requires_base": rb if isinstance(rb, str) else "", "notes": str(o.get("notes") or "")[:2000],
            "published": str(o.get("published") or "")[:40] or None, "package_sha256": o["package_sha256"], "package_bytes": pb}


class TrainerSoftware:
    def __init__(self, cfg, jm, transport=None):
        self.cfg, self.jm, self.transport = cfg, jm, transport
        self.module = "trainer"
        self.layout = swpkg.Layout(cfg.data, self.module) if swpkg else None
        self.base = cfg.software_base
        r = cfg.software_running
        self.running = r if r == BUILTIN or (swpkg and swpkg.parse_version(r)) else BUILTIN
        self.builtin_version = cfg.software_builtin_version or (TRAINER_VERSION if self.running == BUILTIN else None)
        self.keep, self.max_bytes = max(2, int(cfg.software_keep)), int(cfg.software_max_mb) << 20
        self.switch_timeout_s = float(cfg.software_switch_timeout_s)
        self.offers = []                     # trainer versions on the update server (last successful check)
        self.last_check, self.check_error = None, None
        self.checking = False
        self.applying = None                 # version being downloaded / staged (no job may start meanwhile)
        self.last_error = None
        self._lock = threading.Lock()        # one apply at a time
        self._check_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self.pub, self.reason = None, None
        if swpkg is None:
            self.reason = "the trainer launcher is not available in this installation"
        elif not (cfg.software_pubkey or "").strip():
            self.reason = ("Software updates are switched off: no company signing key is configured on this trainer "
                           "(TRAINER_SOFTWARE_PUBKEY).")
        else:
            try:
                self.pub = swpkg.load_public_key(cfg.software_pubkey)
            except swpkg.SoftwareError as e:
                self.reason = f"Software updates are switched off: TRAINER_SOFTWARE_PUBKEY is invalid ({e})."
        if self.reason is None and not self.base:
            self.reason = "Software updates are switched off: this trainer image has no base id (TRAINER_BASE)."
        if self.reason is None and not cfg.software_launcher:
            self.reason = "Software updates are switched off: the trainer was not started by its launcher."
        self.enabled = self.reason is None

    # ---------------- update server ----------------
    def server(self) -> bool:
        return publish.enabled(self.cfg)

    def _client(self, timeout=None):
        return httpx.Client(base_url=self.cfg.update_url, transport=self.transport, follow_redirects=False,
                            timeout=httpx.Timeout(timeout or self.cfg.update_timeout_s, connect=5.0),
                            headers={"Authorization": f"Bearer {self.cfg.publish_key}", "User-Agent": "yolo-cam-trainer"})

    @staticmethod
    def _http_error(r):
        try:
            msg = r.json().get("error")
        except Exception:  # noqa: BLE001
            msg = None
        if r.status_code == 401:
            return "the update server refused the publisher key (UPDATE_PUBLISH_KEY does not match)"
        return f"update server answered HTTP {r.status_code}" + (f": {msg}" if msg else "")

    def check(self) -> dict:
        """Fetch the list of published trainer versions. Raises SoftwareUpdateError (503 no server / 502 server problem)."""
        if not self.server():
            raise SoftwareUpdateError(503, publish.status(self.cfg)["hint"])
        with self._check_lock:
            self.checking = True
            try:
                with self._client(timeout=30.0) as c:
                    r = c.get("/api/updates/trainer-software")
                if r.status_code != 200:
                    raise SoftwareUpdateError(502, self._http_error(r))
                try:
                    lst = r.json().get("versions")
                except (ValueError, AttributeError):
                    lst = None
                if not isinstance(lst, list):
                    raise SoftwareUpdateError(502, "the update server sent an invalid version list")
                offers = {}
                for o in lst:
                    c_ = clean_offer(o)
                    if c_:
                        offers[c_["version"]] = c_
                self.offers = sorted(offers.values(), key=lambda o: _vkey(o["version"]), reverse=True)
                self.last_check, self.check_error = now_iso(), None
                return self.view()
            except httpx.HTTPError as e:
                self.check_error = f"update server unreachable at {self.cfg.update_url} ({type(e).__name__})"
                raise SoftwareUpdateError(502, self.check_error) from None
            except SoftwareUpdateError as e:
                self.check_error = e.msg
                raise
            finally:
                self.checking = False

    def start(self):
        """Background check every TRAINER_SOFTWARE_CHECK_S (only with updates on, an update server and an interval > 0)."""
        if not (self.enabled and self.server() and self.cfg.software_check_s > 0) or self._thread:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True, name="software-check")
        self._thread.start()

    def stop(self):
        self._stop.set()

    def _loop(self):
        if self._stop.wait(5.0):
            return
        while not self._stop.is_set():
            try:
                self.check()
            except SoftwareUpdateError:
                pass                                   # kept in check_error
            except Exception as e:  # noqa: BLE001 - the loop must never die
                self.check_error = f"software check failed: {e}"
            self._stop.wait(max(60.0, self.cfg.software_check_s))

    # ---------------- view ----------------
    def _state(self):
        if self.layout is None:
            return None, None
        return self.layout.read_state(), self.layout.read_request()

    def _why_not(self, version, requires_base, too_big=False):
        if not self.enabled:
            return self.reason
        if version == TRAINER_VERSION:
            return "this version is running"
        if requires_base != self.base:
            return NEEDS_NEW_INSTALL
        if too_big:
            return f"package larger than this trainer accepts ({self.max_bytes >> 20} MB)"
        return None

    def installed(self) -> list:
        if self.layout is None:
            return []
        out = []
        for v in self.layout.installed():
            m = swpkg.read_manifest_unverified(self.layout.versions / v) or {}
            rb = m.get("requires_base") if isinstance(m.get("requires_base"), str) else ""
            why = self._why_not(v, rb)
            out.append({"version": v, "requires_base": rb, "created": m.get("created"), "notes": str(m.get("notes") or "")[:2000],
                        "installable": why is None, "reason": why})
        return out

    def job_running(self):
        """The running trainer job as {id, type, name, phase} or None (switching is blocked while there is one)."""
        jid = self.jm.active_id()
        if not jid:
            return None
        j = self.jm.jobs.get(jid) or {}
        return {"id": jid, "type": j.get("type"), "name": (j.get("params") or {}).get("name"), "phase": j.get("phase")}

    def switch_in_progress(self):
        """Why no job may start right now (a switch is being prepared or running), else None. JobManager.start_guard."""
        if self.applying:
            return f"the trainer software is switching to version {self.applying} - start the job when it is back"
        state, req = self._state()
        if req or (state and state.get("pending")):
            target = (req or {}).get("target") or (state or {}).get("pending")
            return f"the trainer software is switching to version {target} - start the job when it is back"
        return None

    def view(self) -> dict:
        state, req = self._state()
        state = state or {}
        switching = None
        if req:
            switching = {"target": req["target"], "since": req.get("requested"), "phase": "requested"}
        elif state.get("pending"):
            switching = {"target": state["pending"], "since": state.get("pending_since"), "phase": "starting"}
        failed = {}
        for f in state.get("failures") or []:
            if isinstance(f, dict) and isinstance(f.get("version"), str):
                failed[f["version"]] = {"time": f.get("time"), "reason": f.get("reason")}
        installed = self.installed()
        for i in installed:
            i["failed"] = failed.get(i["version"])
        have = {i["version"] for i in installed}
        available = []
        for o in self.offers:
            why = self._why_not(o["version"], o["requires_base"], o["package_bytes"] > self.max_bytes)
            available.append({**o, "installed": o["version"] in have, "installable": why is None, "reason": why,
                              "failed": failed.get(o["version"])})
        cur = _vkey(TRAINER_VERSION)
        newer = [a for a in available if a["installable"] and not a["failed"] and _vkey(a["version"]) > cur]
        job = self.job_running()
        return {"enabled": self.enabled, "reason": self.reason, "version": TRAINER_VERSION, "builtin_version": self.builtin_version,
                "base": self.base, "running": self.running, "installed": installed, "available": available,
                "update_available": newer[0] if newer else None, "last_failure": state.get("last_failure"),
                "previous": state.get("previous"), "switching": switching, "applying": self.applying, "last_error": self.last_error,
                "server": self.server(), "last_check": self.last_check, "check_error": self.check_error, "checking": self.checking,
                "check_interval_s": self.cfg.software_check_s if self.enabled and self.server() else 0,
                "job_running": job, "blocked": self._blocked_text(job), "switch_timeout_s": self.switch_timeout_s}

    @staticmethod
    def _blocked_text(job):
        if not job:
            return None
        what = {"train": "A training", "dataset": "A dataset build", "benchmark": "A benchmark"}.get(job.get("type"), "A job")
        name = f" ({job['name']})" if job.get("name") else ""
        return (f"{what}{name} is running: switching the trainer version is blocked until it has finished or is cancelled "
                "(a running job is never interrupted by a version switch).")

    # ---------------- apply ----------------
    def apply(self, version) -> dict:
        if not self.enabled:
            raise SoftwareUpdateError(409, self.reason)
        if not isinstance(version, str) or not (version == BUILTIN or swpkg.parse_version(version)):
            raise SoftwareUpdateError(422, "version must be 'builtin' or a version name like V2")
        if not self._lock.acquire(blocking=False):
            raise SoftwareUpdateError(409, "a version switch is already in progress - wait for it to finish")
        try:
            state, req = self._state()
            if req or (state and state.get("pending")):
                raise SoftwareUpdateError(409, "a version switch is already in progress - wait for it to finish")
            if version == self.running or (version != BUILTIN and version == TRAINER_VERSION):
                raise SoftwareUpdateError(409, f"version {version} is already running")
            with self.jm.lock:                       # no job may start from here on (start_guard sees `applying`)
                job = self.job_running()
                if job:
                    raise SoftwareUpdateError(409, self._blocked_text(job))
                self.applying = version
            try:
                if version != BUILTIN:
                    self._ensure_installed(version)
                self.prune(version)
                with self.jm.lock:
                    job = self.job_running()             # cannot happen (guard), checked again on purpose
                    if job:
                        raise SoftwareUpdateError(409, self._blocked_text(job))
                    req = self.layout.write_request(version)
            finally:
                self.applying = None
            log.info("software: switch to %s requested (running %s)", version, self.running)
            return {"switching_to": version, "request": req}
        finally:
            self._lock.release()

    def _ensure_installed(self, version):
        vdir = self.layout.versions / version
        if vdir.is_dir():
            try:
                swpkg.verify_dir(vdir, self.pub, self.base, module=self.module)
                return
            except swpkg.SoftwareError as e:
                if e.code == "base":
                    raise SoftwareUpdateError(409, f"version {version} {NEEDS_NEW_INSTALL}")
                log.warning("software: installed %s failed verification (%s): downloading it again", version, e)
        offer = next((o for o in self.offers if o["version"] == version), None)
        if offer is None:
            raise SoftwareUpdateError(404, f"version {version} is not offered by the update server (check for updates again)")
        why = self._why_not(version, offer["requires_base"], offer["package_bytes"] > self.max_bytes)
        if why:
            raise SoftwareUpdateError(409, f"version {version}: {why}")
        if not self.server():
            raise SoftwareUpdateError(503, publish.status(self.cfg)["hint"])
        self.layout.ensure()
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".zip", dir=self.layout.downloads)
        try:
            h, total = hashlib.sha256(), 0
            try:
                with os.fdopen(fd, "wb") as f, self._client(timeout=60.0) as c:
                    with c.stream("GET", f"/api/updates/trainer-software/{version}/package") as r:
                        if r.status_code != 200:
                            r.read()
                            if r.status_code == 404:
                                raise SoftwareUpdateError(404, f"version {version} is no longer available on the update server")
                            raise SoftwareUpdateError(502, self._http_error(r))
                        for b in r.iter_bytes(1 << 20):
                            total += len(b)
                            if total > min(self.max_bytes, offer["package_bytes"]):
                                raise SoftwareUpdateError(422, "download is larger than announced - refused")
                            h.update(b)
                            f.write(b)
            except httpx.HTTPError as e:
                raise SoftwareUpdateError(502, f"download failed (update server unreachable?): {type(e).__name__}") from None
            if h.hexdigest() != offer["package_sha256"] or total != offer["package_bytes"]:
                raise SoftwareUpdateError(422, "downloaded package does not match the published checksum - nothing was installed")
            try:
                m = self.layout.install_zip(tmp, self.pub, self.base)
            except swpkg.SoftwareError as e:
                raise SoftwareUpdateError(409 if e.code == "base" else 422, f"package refused, nothing was installed: {e}")
            if m["version"] != version:
                self.layout.remove(m["version"])
                raise SoftwareUpdateError(422, f"package holds version {m['version']}, not {version}")
            log.info("software: version %s downloaded and verified", version)
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    def prune(self, target=None):
        """Keep at most `keep` installed versions; never the running / current / previous / pending / target one."""
        state = self.layout.read_state()
        protect = {self.running, TRAINER_VERSION, state.get("current"), state.get("previous"), state.get("pending"), target}
        inst = self.layout.installed()                  # newest first
        extra = len(inst) - self.keep
        for v in reversed(inst):
            if extra <= 0:
                break
            if v in protect:
                continue
            try:
                self.layout.remove(v)
                extra -= 1
                log.info("software: pruned old version %s", v)
            except OSError as e:
                log.warning("software: could not prune %s: %s", v, e)
