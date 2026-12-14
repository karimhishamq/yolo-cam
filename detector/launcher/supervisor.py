"""Launcher supervisor: runs ONE detector child process and switches / falls back between detector versions.

States (persisted in /data/software/state.json, written only here):
  current   the committed version ("builtin" = the code baked into the image under /app, or a version name "V<n>" installed
            in /data/software/versions/V<n>); started at boot. A state naming no valid V<n> version (e.g. a legacy
            "x.y.z" name) falls back to the built-in version (swpkg.normalize_state).
  pending   a version being TRIED after a switch request; `current` stays the old version until the trial is committed
  previous  the version that ran before `current`

Switch (request.json written by the detector app, polled every second):
  verify target (signature + hashes + base) -> stop the child (SIGTERM, then SIGKILL after DETECTOR_STOP_TIMEOUT_S) ->
  pending = target -> start it -> trial: /api/detect/health must answer 200 within DETECTOR_SWITCH_TIMEOUT_S (60) and the
  child must still be healthy DETECTOR_SWITCH_GRACE_S (10) later -> commit (previous = current, current = pending).
  If the child exits or never gets healthy: kill it, record {version, reason, time, rolled_back_to} as last_failure and
  start `current` again (the version that worked before).
Crash loop of the committed version: DETECTOR_CRASH_LIMIT (3) exits within DETECTOR_CRASH_WINDOW_S (120) -> record a
  failure and fall back to the built-in version (which is part of the image and always compatible). Restarts in between
  use a growing delay (1, 2, 4 ... 30 s).
Boot: an unfinished trial (container restarted while trying a version) counts as a failed trial; an installed version
  that fails re-verification (tampered volume, other base after an image upgrade) is replaced by the built-in version and
  recorded; a NEW image (built-in version changed since the last boot) starts on its built-in version.
"""
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from . import swpkg
from .swpkg import BUILTIN, SoftwareError

MAX_FAILURES = 20
MAX_HISTORY = 50


def log(*a):
    print("[launcher]", *a, flush=True)


def http_health(port, timeout=2.0):
    def check():
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/detect/health", timeout=timeout) as r:
                return r.status == 200
        except Exception:  # noqa: BLE001 - refused / 503 / timeout = not healthy (yet)
            return False
    return check


class Supervisor:
    def __init__(self, data, builtin_dir, pubkey_b64=None, base=None, host="0.0.0.0", port=8765, switch_timeout_s=60.0,
                 grace_s=10.0, stop_timeout_s=8.0, crash_limit=3, crash_window_s=120.0, poll_s=1.0,
                 spawn=None, health=None, clock=time.monotonic):
        self.layout = swpkg.Layout(data)
        self.builtin_dir = Path(builtin_dir)
        self.builtin_version = swpkg.builtin_version(self.builtin_dir)
        self.base = base
        self.pub, self.pub_error = None, None
        if pubkey_b64:
            try:
                self.pub = swpkg.load_public_key(pubkey_b64)
            except SoftwareError as e:
                self.pub_error = f"DETECTOR_SOFTWARE_PUBKEY is invalid: {e}"
        self.host, self.port = host, int(port)
        self.switch_timeout_s, self.grace_s, self.stop_timeout_s = float(switch_timeout_s), float(grace_s), float(stop_timeout_s)
        self.crash_limit, self.crash_window_s, self.poll_s = int(crash_limit), float(crash_window_s), float(poll_s)
        self.spawn = spawn or self._spawn
        self.health = health or http_health(self.port)
        self.clock = clock
        self.state = swpkg.default_state()
        self.child = None
        self.running = None            # target the child runs
        self.trial = None              # {"started": t, "healthy_since": t|None} while `pending` is tried
        self.crashes = []              # clock times of unexpected exits of the committed version
        self.restart_at = None         # clock time to restart after a crash
        self.stopping = False

    # ---------------- state helpers ----------------
    def save(self):
        self.layout.write_state(self.state)

    def _event(self, event, **kw):
        self.state["history"] = (self.state["history"] + [{"time": swpkg.now_iso(), "event": event, **kw}])[-MAX_HISTORY:]

    def _failure(self, version, reason, rolled_back_to):
        f = {"version": version, "reason": str(reason)[:500], "time": swpkg.now_iso(), "rolled_back_to": rolled_back_to}
        self.state["last_failure"] = f
        self.state["failures"] = (self.state["failures"] + [f])[-MAX_FAILURES:]
        self._event("failure", version=version, reason=f["reason"], rolled_back_to=rolled_back_to)
        log(f"version {version} failed: {f['reason']} -> {rolled_back_to}")

    def root_of(self, target) -> Path:
        """Directory to run `target` from; installed versions are re-verified first (raises SoftwareError)."""
        if target == BUILTIN:
            return self.builtin_dir
        if self.pub is None:
            raise SoftwareError(self.pub_error or "no public key configured (DETECTOR_SOFTWARE_PUBKEY): installed versions cannot be verified", "key")
        if self.base is None:
            raise SoftwareError("this image has no base id (DETECTOR_BASE)", "base")
        vdir = self.layout.vdir(target)
        if not vdir.is_dir():
            raise SoftwareError(f"version {target} is not installed")
        swpkg.verify_dir(vdir, self.pub, self.base)
        return vdir

    # ---------------- child process ----------------
    def child_env(self, target, root):
        env = dict(os.environ)
        pp = env.get("PYTHONPATH")
        env.update(DETECTOR_LAUNCHER="1", DETECTOR_RUNNING=target, DETECTOR_BUILTIN_VERSION=self.builtin_version or "",
                   DETECTOR_BUILTIN_DIR=str(self.builtin_dir), DETECTOR_WEB=str(Path(root) / "web"), PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=str(self.builtin_dir) + (os.pathsep + pp if pp else ""))   # `import launcher` from any version
        if self.base:
            env["DETECTOR_BASE"] = self.base
        return env

    def child_cmd(self, root):
        return [sys.executable, "-m", "uvicorn", "app.server:app", "--app-dir", str(root), "--host", self.host, "--port",
                str(self.port), "--ws-max-size", "8388608", "--no-access-log", "--no-server-header"]

    def _spawn(self, target, root):
        kw = {"start_new_session": True} if os.name == "posix" else {}
        return subprocess.Popen(self.child_cmd(root), cwd=str(root), env=self.child_env(target, root), **kw)

    def start(self, target):
        """Start `target`; if it is an installed version that fails verification, record it and start the built-in one.
        Returns the target actually started."""
        try:
            root = self.root_of(target)
        except SoftwareError as e:
            if target == BUILTIN:
                raise
            self._failure(target, f"verification failed: {e}", BUILTIN)
            if self.state["current"] == target:
                self.state["previous"], self.state["current"] = target, BUILTIN
            if self.state["pending"] == target:
                self.state["pending"] = self.state["pending_since"] = None
                self.trial = None
            self.save()
            return self.start(BUILTIN)
        log(f"starting detector {target} ({self.builtin_version if target == BUILTIN else target}) from {root}")
        self.child, self.running = self.spawn(target, root), target
        return target

    def stop_child(self):
        p, self.child = self.child, None
        if p is None or p.poll() is not None:
            return
        try:
            p.terminate()                                    # SIGTERM: uvicorn shuts down gracefully (teach processes too)
            p.wait(timeout=self.stop_timeout_s)
        except subprocess.TimeoutExpired:
            log("detector did not stop in time: killing it")
            if os.name == "posix":
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
            try:
                p.kill()
                p.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
        except OSError:
            pass

    # ---------------- lifecycle ----------------
    def boot(self):
        self.layout.ensure()
        self.layout.cleanup()
        self.state = self.layout.read_state()
        s = self.state
        if s["builtin_version"] != self.builtin_version:
            if s["builtin_version"] is not None and s["current"] != BUILTIN:
                log(f"new detector installation (built-in {s['builtin_version']} -> {self.builtin_version}): starting the built-in version")
                self._event("new_installation", version=self.builtin_version, was=s["current"])
                s["previous"], s["current"] = s["current"], BUILTIN
            s["builtin_version"] = self.builtin_version
        if s["pending"]:
            self._failure(s["pending"], "the detector restarted while this version was being tried", s["current"])
            s["pending"] = s["pending_since"] = None
        self.save()
        try:                                                  # a request left over from before the restart is dropped
            self.layout.request_path.unlink()
        except OSError:
            pass
        self.start(s["current"])

    def request(self, req):
        """Handle a switch request {"target": ...}."""
        target, s = req.get("target"), self.state
        if self.trial is not None:
            log(f"switch to {target} ignored: another switch is in progress")
            return
        if target == s["current"]:
            log(f"switch to {target} ignored: already running")
            return
        try:
            self.root_of(target)
        except SoftwareError as e:
            self._failure(target, f"verification failed: {e}", s["current"])
            self.save()
            return
        log(f"switching {s['current']} -> {target}")
        self.stop_child()
        s["pending"], s["pending_since"] = target, swpkg.now_iso()
        self._event("switch", version=target, was=s["current"])
        self.save()
        self.trial = {"started": self.clock(), "healthy_since": None}
        self.crashes, self.restart_at = [], None
        if self.start(target) != target:                      # failed verification at start: already back on builtin
            self.trial = None

    def fail_trial(self, reason):
        s = self.state
        target, back = s["pending"], s["current"]
        self.stop_child()
        self.trial = None
        s["pending"] = s["pending_since"] = None
        self._failure(target, reason, back)
        self.save()
        self.start(back)

    def commit_trial(self):
        s = self.state
        log(f"version {s['pending']} is healthy: committed")
        self._event("committed", version=s["pending"], was=s["current"])
        s["previous"], s["current"] = s["current"], s["pending"]
        s["pending"] = s["pending_since"] = None
        s["last_failure"] = None
        self.trial = None
        self.save()

    def crashed(self, code):
        s, now = self.state, self.clock()
        self.crashes = [t for t in self.crashes if now - t <= self.crash_window_s] + [now]
        log(f"detector {self.running} exited unexpectedly (code {code})")
        if len(self.crashes) >= self.crash_limit and s["current"] != BUILTIN:
            failed = s["current"]
            s["previous"], s["current"] = failed, BUILTIN
            self._failure(failed, f"crashed {len(self.crashes)} times within {int(self.crash_window_s)} s (last exit code {code})", BUILTIN)
            self.save()
            self.crashes, self.restart_at = [], None
            self.start(BUILTIN)
            return
        self.restart_at = now + min(30.0, 2.0 ** (len(self.crashes) - 1))

    def tick(self):
        """One supervision step (called every poll_s)."""
        now = self.clock()
        if self.trial is not None:
            code = self.child.poll() if self.child else -1
            if code is not None:
                self.fail_trial(f"exited with code {code} while starting")
                return
            if self.health():
                if self.trial["healthy_since"] is None:
                    self.trial["healthy_since"] = now
                if now - self.trial["healthy_since"] >= self.grace_s:
                    self.commit_trial()
                return
            self.trial["healthy_since"] = None
            if now - self.trial["started"] >= self.switch_timeout_s:
                self.fail_trial(f"did not become healthy within {int(self.switch_timeout_s)} s")
            return
        if self.child is None:
            if self.restart_at is not None and now >= self.restart_at:
                self.restart_at = None
                self.start(self.state["current"])
        else:
            code = self.child.poll()
            if code is not None:
                self.child = None
                self.crashed(code)
                return
        req = self.layout.take_request()
        if req:
            self.request(req)

    def reap(self):
        """PID 1 in a container without an init: reap orphaned grandchildren (our own child's status is kept)."""
        if os.name != "posix" or os.getpid() != 1:
            return
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return
            if pid == 0:
                return
            if self.child is not None and pid == self.child.pid:
                self.child.returncode = os.waitstatus_to_exitcode(status)

    def run(self):
        def stop(signum, frame):
            self.stopping = True
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        self.boot()
        while not self.stopping:
            time.sleep(self.poll_s)
            self.reap()
            if not self.stopping:
                self.tick()
        log("stopping")
        self.stop_child()
        return 0


def from_env(builtin_dir=None):
    e = os.environ
    from .base import image_base
    return Supervisor(data=e.get("DETECTOR_DATA", "/data"),
                      builtin_dir=builtin_dir or e.get("DETECTOR_BUILTIN_DIR") or Path(__file__).resolve().parent.parent,
                      pubkey_b64=(e.get("DETECTOR_SOFTWARE_PUBKEY") or "").strip() or None, base=image_base(),
                      host=e.get("DETECTOR_HOST", "0.0.0.0"), port=int(e.get("DETECTOR_PORT") or 8765),
                      switch_timeout_s=float(e.get("DETECTOR_SWITCH_TIMEOUT_S") or 60),
                      grace_s=float(e.get("DETECTOR_SWITCH_GRACE_S") or 10),
                      stop_timeout_s=float(e.get("DETECTOR_STOP_TIMEOUT_S") or 8))
