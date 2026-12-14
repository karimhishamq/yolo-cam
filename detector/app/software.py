"""Detector SOFTWARE updates (the "System updates" tab). Model updates are app/updates.py; this is the detector's own code.

A detector version is a signed code package (app/ + web/ only, see launcher/swpkg.py) published on the update server.
The software list arrives with the normal update check (app/updates.py, same poller, field "software" of the reply); this
module only keeps it, downloads + verifies + stages a chosen version and asks the LAUNCHER (the container's main process,
launcher/supervisor.py) to switch. The launcher stops this process, starts the target, watches its health and rolls back by
itself if it does not come up. This process never writes state.json (the launcher's), only request.json.

Requirements (else `enabled` is false and `reason` says why; the running and built-in versions are still shown):
  - started by the launcher (env DETECTOR_LAUNCHER=1, set by `python -m launcher`)
  - DETECTOR_SOFTWARE_PUBKEY: the company's ed25519 public key (base64, raw 32 bytes)
  - the image's base id (DETECTOR_BASE, baked into the image at build time)
Switching to the built-in version or to a version already installed in /data/software/versions works without the update
server; installing a new one needs it. At most `keep` (5) installed versions are kept; older ones are pruned (never the
running, current, previous or pending one).
"""
import asyncio
import hashlib
import logging
import os
import re
import tempfile

import httpx

from . import DETECTOR_VERSION

log = logging.getLogger("detector")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
BUILTIN = "builtin"
NEEDS_NEW_INSTALL = "needs a new detector installation (built for other libraries)"

try:                                    # the launcher package is part of the image (PYTHONPATH set by the launcher)
    from launcher import swpkg
    from launcher.base import image_base
except ImportError:                     # pragma: no cover - only when run outside the image without the launcher
    swpkg, image_base = None, lambda: None


class SoftwareUpdateError(Exception):
    def __init__(self, status, msg):
        super().__init__(msg)
        self.status, self.msg = status, msg


def _vkey(v):
    return swpkg.version_key(v) if swpkg else (-1,)


def clean_offer(o):
    """Keep a server-sent software entry only if it is well-formed (the server is not trusted blindly)."""
    if not isinstance(o, dict) or swpkg is None or swpkg.parse_version(o.get("version")) is None:
        return None
    if o.get("kind", "detector") != "detector":         # never offer another module's package (the server does not either)
        return None
    if not SHA_RE.match(str(o.get("package_sha256") or "")):
        return None
    pb = o.get("package_bytes")
    if not isinstance(pb, int) or isinstance(pb, bool) or pb < 1:
        return None
    rb = o.get("requires_base")
    return {"version": o["version"], "requires_base": rb if isinstance(rb, str) else "", "notes": str(o.get("notes") or "")[:2000],
            "published": str(o.get("published") or "")[:40] or None, "package_sha256": o["package_sha256"], "package_bytes": pb}


class SoftwareManager:
    def __init__(self, data, updater, pubkey_b64="", base=None, running=BUILTIN, launcher=False, builtin_version=None,
                 keep=5, max_mb=50, switch_timeout_s=60.0):
        self.updater = updater
        self.layout = swpkg.Layout(data) if swpkg else None
        self.base = base
        self.running = running if running == BUILTIN or (swpkg and swpkg.parse_version(running)) else BUILTIN
        self.launcher = launcher
        self.builtin_version = builtin_version or (DETECTOR_VERSION if self.running == BUILTIN else None)
        self.keep, self.max_bytes, self.switch_timeout_s = max(2, int(keep)), int(max_mb) << 20, float(switch_timeout_s)
        self.offers = []                     # software versions visible to this customer (last successful check)
        self.server_current = None
        self.applying = None                 # version being downloaded / staged
        self.last_error = None
        self._lock = asyncio.Lock()
        self.pub, self.reason = None, None
        if swpkg is None:
            self.reason = "the detector launcher is not available in this installation"
        elif not (pubkey_b64 or "").strip():
            self.reason = ("Software updates are switched off: no company signing key is configured on this detector "
                           "(DETECTOR_SOFTWARE_PUBKEY).")
        else:
            try:
                self.pub = swpkg.load_public_key(pubkey_b64)
            except swpkg.SoftwareError as e:
                self.reason = f"Software updates are switched off: DETECTOR_SOFTWARE_PUBKEY is invalid ({e})."
        if self.reason is None and not base:
            self.reason = "Software updates are switched off: this detector image has no base id (DETECTOR_BASE)."
        if self.reason is None and not launcher:
            self.reason = "Software updates are switched off: the detector was not started by its launcher."
        self.enabled = self.reason is None

    # ---- update check integration (app/updates.py calls these) ----
    def report(self) -> dict:
        return {"detector_base": self.base, "software_running": self.running}

    def ingest(self, sw):
        """`software` field of the check reply: {"current", "available": [...]}. None/junk -> no offers."""
        if not isinstance(sw, dict):
            self.offers = []
            return
        offers = {}
        for o in sw.get("available") or []:
            c = clean_offer(o)
            if c:
                offers[c["version"]] = c
        self.offers = sorted(offers.values(), key=lambda o: _vkey(o["version"]), reverse=True)

    # ---- view ----
    def _state(self):
        if self.layout is None:
            return None, None
        return self.layout.read_state(), self.layout.read_request()

    def _why_not(self, version, requires_base, too_big=False):
        if not self.enabled:
            return self.reason
        if version == DETECTOR_VERSION:
            return "this version is running"
        if requires_base != self.base:
            return NEEDS_NEW_INSTALL
        if too_big:
            return f"package larger than this detector accepts ({self.max_bytes >> 20} MB)"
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

    def view(self) -> dict:
        state, req = self._state()
        state = state or {}
        switching = None
        if req:
            switching = {"target": req["target"], "since": req.get("requested"), "phase": "requested"}
        elif state.get("pending"):
            switching = {"target": state["pending"], "since": state.get("pending_since"), "phase": "starting"}
        # versions that already failed to start here stay selectable (a deliberate retry) but are never offered as
        # "Update available" again, also after the customer moved to another version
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
        cur = _vkey(DETECTOR_VERSION)
        newer = [a for a in available if a["installable"] and not a["failed"] and _vkey(a["version"]) > cur]
        up = self.updater
        return {"enabled": self.enabled, "reason": self.reason, "version": DETECTOR_VERSION, "builtin_version": self.builtin_version,
                "base": self.base, "running": self.running, "installed": installed, "available": available,
                "update_available": newer[0] if newer else None, "last_failure": state.get("last_failure"),
                "previous": state.get("previous"), "switching": switching, "applying": self.applying, "last_error": self.last_error,
                "server": bool(up and up.enabled), "last_check": up.last_check if up else None,
                "check_error": up.last_error if up else None, "switch_timeout_s": self.switch_timeout_s}

    # ---- apply ----
    def _busy(self):
        state, req = self._state()
        return bool(req) or bool(state and state.get("pending"))

    async def apply(self, version) -> dict:
        if not self.enabled:
            raise SoftwareUpdateError(409, self.reason)
        if not isinstance(version, str) or not (version == BUILTIN or swpkg.parse_version(version)):
            raise SoftwareUpdateError(422, "version must be 'builtin' or a version name like V2")
        if self._lock.locked() or self._busy():
            raise SoftwareUpdateError(409, "a version switch is already in progress - wait for it to finish")
        async with self._lock:
            if version == self.running or (version != BUILTIN and version == DETECTOR_VERSION):
                raise SoftwareUpdateError(409, f"version {version} is already running")
            if version != BUILTIN:
                self.applying = version
                try:
                    await self._ensure_installed(version)
                finally:
                    self.applying = None
            await asyncio.get_running_loop().run_in_executor(None, self.prune, version)
            req = self.layout.write_request(version)
            log.info("software: switch to %s requested (running %s)", version, self.running)
            return {"switching_to": version, "request": req}

    async def _ensure_installed(self, version):
        loop = asyncio.get_running_loop()
        vdir = self.layout.versions / version
        if vdir.is_dir():
            try:
                await loop.run_in_executor(None, lambda: swpkg.verify_dir(vdir, self.pub, self.base))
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
        up = self.updater
        if not (up and up.enabled) or up.config_error:
            raise SoftwareUpdateError(503, "no update server is configured (UPDATE_SERVER_URL / UPDATE_CLIENT_KEY)")
        self.layout.ensure()
        fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=".zip", dir=self.layout.downloads)
        try:
            h, total = hashlib.sha256(), 0
            try:
                with os.fdopen(fd, "wb") as f:
                    async with up._client(timeout=60.0) as c:
                        async with c.stream("GET", f"{up.url}/api/updates/software/{version}/package") as r:
                            if r.status_code != 200:
                                await r.aread()
                                if r.status_code == 404:
                                    raise SoftwareUpdateError(404, f"version {version} is no longer available on the update server")
                                raise SoftwareUpdateError(502, up._http_error(r))
                            async for b in r.aiter_bytes(1 << 20):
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
                m = await loop.run_in_executor(None, lambda: self.layout.install_zip(tmp, self.pub, self.base))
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
        protect = {self.running, DETECTOR_VERSION, state.get("current"), state.get("previous"), state.get("pending"), target}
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
