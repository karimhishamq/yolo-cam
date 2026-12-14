"""Launcher state machine (launcher/supervisor.py): boot, switch trial + commit, rollback on exit / timeout / bad
verification, crash loop -> built-in, new installation. Most tests use a fake child + fake clock (no processes);
test_real_processes_* run real child processes (a tiny health server, tests/fake_child.py)."""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from launcher import swpkg
from launcher.supervisor import Supervisor
from sw_helpers import BASE, keypair, make_pkg

HERE = Path(__file__).resolve().parent
DET = HERE.parent
LAUNCHER_PARENT = Path(swpkg.__file__).resolve().parent.parent      # /app in the image, the repo root in a checkout


class FakeProc:
    n = 0

    def __init__(self, target):
        FakeProc.n += 1
        self.pid, self.target, self.returncode, self.terminated = 1000 + FakeProc.n, target, None, False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        self.returncode = -15

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


class Rig:
    """Supervisor with a fake child, fake health (per running target) and a manual clock."""

    def __init__(self, tmp, builtin_version="V2", **kw):
        self.tmp = tmp
        self.key, self.pub_b64 = keypair()
        self.pub = swpkg.load_public_key(self.pub_b64)
        self.builtin = tmp / "builtin"
        (self.builtin / "app").mkdir(parents=True, exist_ok=True)
        (self.builtin / "app" / "__init__.py").write_text(f'DETECTOR_VERSION = "{builtin_version}"\n')
        self.t = 0.0
        self.healthy = {"builtin": True}
        self.procs = []
        self.data = tmp / "data"
        opts = dict(switch_timeout_s=60, grace_s=10, crash_limit=3, crash_window_s=120)
        opts.update(kw)
        self.sup = Supervisor(self.data, self.builtin, self.pub_b64, BASE, spawn=self.spawn, health=self.health,
                              clock=lambda: self.t, **opts)
        self.lay = self.sup.layout

    def spawn(self, target, root):
        p = FakeProc(target)
        p.root = root
        self.procs.append(p)
        return p

    def health(self):
        return self.healthy.get(self.sup.running, False)

    def install(self, version, base=BASE, healthy=True):
        self.lay.ensure()
        self.lay.install_zip(make_pkg(self.tmp / f"{version}.zip", self.key, version, base=base), self.pub, None)
        self.healthy[version] = healthy

    def tick(self, dt=1.0, n=1):
        for _ in range(n):
            self.t += dt
            self.sup.tick()

    @property
    def state(self):
        return self.lay.read_state()


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def test_boot_runs_builtin_and_writes_state(rig):
    rig.sup.boot()
    assert rig.sup.running == "builtin" and rig.procs[-1].root == rig.builtin
    s = rig.state
    assert s["current"] == "builtin" and s["builtin_version"] == "V2" and s["pending"] is None


def test_switch_trial_commit(rig):
    rig.install("V3")
    rig.sup.boot()
    rig.lay.write_request("V3")
    rig.tick()
    old = rig.procs[0]
    assert old.terminated and rig.sup.running == "V3" and rig.procs[-1].root == rig.lay.versions / "V3"
    assert rig.state["pending"] == "V3" and rig.state["current"] == "builtin" and not rig.lay.request_path.exists()
    rig.tick(n=5)
    assert rig.state["pending"] == "V3"            # healthy, but the grace period is not over yet
    rig.tick(n=6)
    s = rig.state
    assert s["current"] == "V3" and s["previous"] == "builtin" and s["pending"] is None and s["last_failure"] is None
    assert [h["event"] for h in s["history"]] == ["switch", "committed"]
    # back to the built-in version (revert)
    rig.lay.write_request("builtin")
    rig.tick(n=12)
    s = rig.state
    assert s["current"] == "builtin" and s["previous"] == "V3" and rig.sup.running == "builtin"


def test_trial_child_exits_rolls_back(rig):
    rig.install("V3", healthy=False)
    rig.sup.boot()
    rig.lay.write_request("V3")
    rig.tick()
    rig.procs[-1].returncode = 1                      # crashes while starting
    rig.tick()
    s = rig.state
    assert s["current"] == "builtin" and s["pending"] is None and rig.sup.running == "builtin"
    f = s["last_failure"]
    assert f["version"] == "V3" and "exited with code 1" in f["reason"] and f["rolled_back_to"] == "builtin"
    assert s["failures"] == [f]


def test_trial_timeout_rolls_back_to_previous_working_version(rig):
    rig.install("V3")
    rig.install("V4", healthy=False)
    rig.sup.boot()
    rig.lay.write_request("V3")
    rig.tick(n=12)
    assert rig.state["current"] == "V3"
    rig.lay.write_request("V4")
    rig.tick(n=59)
    assert rig.state["pending"] == "V4"
    rig.tick(n=2)
    s = rig.state
    assert s["current"] == "V3" and s["pending"] is None and rig.sup.running == "V3"
    assert s["last_failure"]["version"] == "V4" and "did not become healthy within 60 s" in s["last_failure"]["reason"]
    assert s["last_failure"]["rolled_back_to"] == "V3"
    # a later successful switch clears last_failure
    rig.healthy["V4"] = True
    rig.lay.write_request("V4")
    rig.tick(n=12)
    assert rig.state["current"] == "V4" and rig.state["last_failure"] is None and len(rig.state["failures"]) == 1


def test_unhealthy_during_grace_restarts_the_grace_period(rig):
    rig.install("V3")
    rig.sup.boot()
    rig.lay.write_request("V3")
    rig.tick(n=5)
    rig.healthy["V3"] = False
    rig.tick()
    rig.healthy["V3"] = True
    rig.tick(n=8)
    assert rig.state["pending"] == "V3"
    rig.tick(n=3)
    assert rig.state["current"] == "V3"


def test_request_for_tampered_or_missing_version_is_refused(rig):
    rig.install("V3")
    (rig.lay.versions / "V3" / "app" / "server.py").write_text("evil = 1\n")
    rig.sup.boot()
    first = rig.procs[-1]
    rig.lay.write_request("V3")
    rig.tick()
    s = rig.state
    assert rig.sup.running == "builtin" and not first.terminated and s["pending"] is None
    assert s["last_failure"]["version"] == "V3" and "modified after installation" in s["last_failure"]["reason"]
    rig.lay.write_request("V99")
    rig.tick()
    assert "not installed" in rig.state["last_failure"]["reason"] and rig.sup.running == "builtin"


def test_request_for_running_version_is_ignored(rig):
    rig.sup.boot()
    rig.lay.write_request("builtin")
    rig.tick()
    assert len(rig.procs) == 1 and not rig.procs[0].terminated and not rig.lay.request_path.exists()


def test_boot_with_unfinished_trial_counts_as_failure(rig):
    rig.install("V3")
    rig.lay.write_state({**swpkg.default_state(), "builtin_version": "V2", "pending": "V3"})
    rig.lay.write_request("V3")                      # stale request from before the restart: dropped
    rig.sup.boot()
    s = rig.state
    assert s["pending"] is None and s["current"] == "builtin" and rig.sup.running == "builtin"
    assert "restarted while this version was being tried" in s["last_failure"]["reason"]
    assert not rig.lay.request_path.exists()


def test_boot_reverifies_current_and_falls_back_to_builtin(rig):
    rig.install("V3")
    rig.lay.write_state({**swpkg.default_state(), "builtin_version": "V2", "current": "V3", "previous": "builtin"})
    (rig.lay.versions / "V3" / "web" / "index.html").write_text("<script>evil()</script>")
    rig.sup.boot()
    s = rig.state
    assert rig.sup.running == "builtin" and s["current"] == "builtin" and s["previous"] == "V3"
    assert s["last_failure"]["version"] == "V3" and "verification failed" in s["last_failure"]["reason"]


def test_boot_installed_version_of_other_base_falls_back(rig):
    rig.install("V3", base="old-base")
    rig.lay.write_state({**swpkg.default_state(), "builtin_version": "V2", "current": "V3"})
    rig.sup.boot()
    assert rig.sup.running == "builtin" and "new detector installation" in rig.state["last_failure"]["reason"]


def test_boot_without_public_key_runs_builtin(tmp_path):
    r = Rig(tmp_path)
    r.install("V3")
    r.lay.write_state({**swpkg.default_state(), "builtin_version": "V2", "current": "V3"})
    sup = Supervisor(r.data, r.builtin, None, BASE, spawn=r.spawn, health=r.health, clock=lambda: r.t)
    sup.boot()
    assert sup.running == "builtin" and "DETECTOR_SOFTWARE_PUBKEY" in r.state["last_failure"]["reason"]


def test_new_installation_starts_builtin(rig):
    rig.install("V3")
    rig.lay.write_state({**swpkg.default_state(), "builtin_version": "V1", "current": "V3"})
    rig.sup.boot()
    s = rig.state
    assert rig.sup.running == "builtin" and s["current"] == "builtin" and s["builtin_version"] == "V2"
    assert s["last_failure"] is None and s["history"][-1]["event"] == "new_installation"


def test_crash_loop_of_committed_version_falls_back_to_builtin(rig):
    rig.install("V3")
    rig.sup.boot()
    rig.lay.write_request("V3")
    rig.tick(n=12)
    assert rig.state["current"] == "V3"
    n0 = len(rig.procs)
    rig.procs[-1].returncode = 1
    rig.tick()                                           # crash 1 -> restart after 1 s
    assert rig.sup.child is None
    rig.tick()
    assert len(rig.procs) == n0 + 1 and rig.sup.running == "V3"
    rig.procs[-1].returncode = 1
    rig.tick()                                           # crash 2 -> restart after 2 s
    rig.tick(n=2)
    assert len(rig.procs) == n0 + 2
    rig.procs[-1].returncode = 1
    rig.tick()                                           # crash 3 within 120 s -> built-in
    s = rig.state
    assert rig.sup.running == "builtin" and s["current"] == "builtin" and s["previous"] == "V3"
    assert "crashed 3 times" in s["last_failure"]["reason"]


def test_builtin_crashes_are_restarted_with_backoff(rig):
    rig.sup.boot()
    for i in range(5):
        rig.procs[-1].returncode = 1
        rig.tick(dt=0.1)
        assert rig.sup.child is None
        rig.tick(dt=min(30, 2 ** i) + 0.1)
        assert rig.sup.running == "builtin" and rig.sup.child is not None
    assert rig.state["current"] == "builtin" and rig.state["last_failure"] is None


def test_requests_during_a_trial_are_ignored(rig):
    rig.install("V3")
    rig.install("V4")
    rig.sup.boot()
    rig.lay.write_request("V3")
    rig.tick()
    rig.lay.write_request("V4")
    rig.tick()
    assert rig.state["pending"] == "V3" and rig.lay.request_path.exists()   # left for after the trial
    rig.tick(n=11)
    assert rig.state["current"] == "V3"
    rig.tick()                                                                  # now handled
    assert rig.state["pending"] == "V4"


def test_child_env(rig):
    rig.install("V3")
    env = rig.sup.child_env("V3", rig.lay.versions / "V3")
    assert env["DETECTOR_LAUNCHER"] == "1" and env["DETECTOR_RUNNING"] == "V3" and env["DETECTOR_BUILTIN_VERSION"] == "V2"
    assert env["DETECTOR_BASE"] == BASE and env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["DETECTOR_WEB"] == str(rig.lay.versions / "V3" / "web")
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(LAUNCHER_PARENT)          # `import launcher` from any version
    cmd = rig.sup.child_cmd(rig.lay.versions / "V3")
    assert cmd[1:4] == ["-m", "uvicorn", "app.server:app"] and cmd[cmd.index("--app-dir") + 1] == str(rig.lay.versions / "V3")
    assert "--ws-max-size" in cmd and "--no-access-log" in cmd


# ---------------- real child processes ----------------
def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class RealSup(Supervisor):
    """Real subprocesses, but tests/fake_child.py instead of uvicorn (behaviour per version from FAKE_CHILD)."""

    def child_cmd(self, root):
        return [sys.executable, str(HERE / "fake_child.py"), str(self.port)]


def wait_for(cond, sup, timeout=20):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        sup.tick()
        if cond():
            return True
        time.sleep(0.1)
    return False


def test_real_processes_switch_commit_and_rollback(tmp_path, monkeypatch):
    r = Rig(tmp_path)
    r.install("V3")
    r.install("V4")
    monkeypatch.setenv("FAKE_CHILD", "V4=exit")
    port = free_port()
    sup = RealSup(r.data, r.builtin, r.pub_b64, BASE, port=port, switch_timeout_s=15, grace_s=0.5, stop_timeout_s=5)
    lay = sup.layout
    sup.boot()
    try:
        assert wait_for(sup.health, sup), "built-in child never healthy"
        lay.write_request("V3")
        assert wait_for(lambda: lay.read_state()["current"] == "V3", sup), lay.read_state()
        lay.write_request("V4")
        assert wait_for(lambda: lay.read_state()["last_failure"] is not None, sup), lay.read_state()
        s = lay.read_state()
        assert s["current"] == "V3" and s["last_failure"]["version"] == "V4" and "exited with code 3" in s["last_failure"]["reason"]
        assert wait_for(sup.health, sup) and sup.running == "V3"
    finally:
        sup.stop_child()


@pytest.mark.skipif(sys.platform == "win32", reason="SIGTERM forwarding is POSIX-only")
def test_real_launcher_forwards_sigterm(tmp_path):
    r = Rig(tmp_path)
    port = free_port()
    script = tmp_path / "run_launcher.py"
    script.write_text(
        "import sys\n"
        f"sys.path[:0] = [{str(DET)!r}, {str(HERE)!r}, {str(LAUNCHER_PARENT)!r}]\n"
        "from test_launcher import RealSup\n"
        f"sys.exit(RealSup({str(r.data)!r}, {str(r.builtin)!r}, None, 'b', port={port}, poll_s=0.2).run())\n")
    p = subprocess.Popen([sys.executable, str(script)])
    try:
        from launcher.supervisor import http_health
        h = http_health(port)
        t0 = time.monotonic()
        while not h() and time.monotonic() - t0 < 20:
            time.sleep(0.2)
        assert h()
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=15) == 0
        assert not h()                                   # the child is gone too
    finally:
        if p.poll() is None:
            p.kill()
    assert json.loads((r.data / "software" / "state.json").read_text())["current"] == "builtin"


@pytest.mark.parametrize("old_builtin", ["1.2.0", "V2"])
def test_legacy_version_names_in_state_and_volume_are_ignored(rig, old_builtin):
    """A volume from before the V<n> names (x.y.z directories, state, request): boot falls back to the built-in version,
    legacy directories are never run, listed or removed, and switching to a V<n> version still works."""
    rig.install("V3")
    for legacy in ("1.2.1", "1.2.2"):
        shutil.copytree(rig.lay.versions / "V3", rig.lay.versions / legacy)       # complete, signed content, old name
    rig.lay.write_state({**swpkg.default_state(), "builtin_version": old_builtin, "current": "1.2.2", "previous": "1.2.1",
                         "pending": "1.2.1", "failures": [{"version": "1.2.1", "reason": "old", "time": "t"}]})
    rig.lay.request_path.write_text('{"target": "1.2.1", "id": "x"}')
    rig.sup.boot()
    s = rig.state
    assert rig.sup.running == "builtin" and rig.procs[-1].root == rig.builtin
    assert s["current"] == "builtin" and s["previous"] is None and s["pending"] is None and s["builtin_version"] == "V2"
    assert rig.lay.installed() == ["V3"] and not rig.lay.request_path.exists()
    rig.lay.request_path.write_text('{"target": "1.2.2", "id": "y"}')          # a legacy request is dropped, not run
    rig.tick()
    assert rig.sup.running == "builtin" and not rig.lay.request_path.exists() and len(rig.procs) == 1
    with pytest.raises(swpkg.SoftwareError):
        rig.sup.root_of("1.2.2")
    rig.lay.write_request("V3")
    rig.tick()
    rig.tick(n=11)
    assert rig.state["current"] == "V3" and rig.sup.running == "V3"
    assert (rig.lay.versions / "1.2.1").is_dir() and (rig.lay.versions / "1.2.2").is_dir()
