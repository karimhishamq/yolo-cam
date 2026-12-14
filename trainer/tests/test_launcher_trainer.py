"""The shared launcher (launcher/, repo root; /app/launcher in the image) running the TRAINER module: profile (uvicorn
target, port, health path, env prefix), switch trial + commit + rollback with a fake clock, kind separation (a detector
package is never run as a trainer version), env configuration, the trainer base id and the package builder. The full state
machine is covered by detector/tests/test_launcher.py (same code, detector module)."""
import os
import shutil
import socket
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

from launcher import swpkg
from launcher.base import compute_base
from launcher.modules import DETECTOR, TRAINER, get
from launcher.supervisor import Supervisor, from_env
from sw_helpers import BASE, keypair, make_pkg

HERE = Path(__file__).resolve().parent
TRN = HERE.parent
LAUNCHER = Path(swpkg.__file__).resolve().parent
REPO = TRN.parent
TOOL = REPO / "tools" / "build_package.py"


class FakeProc:
    n = 0

    def __init__(self, target):
        FakeProc.n += 1
        self.pid, self.target, self.returncode, self.terminated = 5000 + FakeProc.n, target, None, False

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
    def __init__(self, tmp, builtin_version="V2", **kw):
        self.tmp = tmp
        self.key, self.pub_b64 = keypair()
        self.pub = swpkg.load_public_key(self.pub_b64)
        self.builtin = tmp / "builtin"
        (self.builtin / "app").mkdir(parents=True, exist_ok=True)
        (self.builtin / "app" / "__init__.py").write_text(f'TRAINER_VERSION = "{builtin_version}"\n')
        self.t = 0.0
        self.healthy = {"builtin": True}
        self.procs = []
        self.data = tmp / "data"
        self.sup = Supervisor(self.data, self.builtin, self.pub_b64, BASE, spawn=self.spawn, health=self.health,
                              clock=lambda: self.t, module="trainer", **kw)
        self.lay = self.sup.layout

    def spawn(self, target, root):
        p = FakeProc(target)
        p.root = root
        self.procs.append(p)
        return p

    def health(self):
        return self.healthy.get(self.sup.running, False)

    def install(self, version, healthy=True):
        self.lay.ensure()
        self.lay.install_zip(make_pkg(self.tmp / f"{version}.zip", self.key, version), self.pub, None)
        self.healthy[version] = healthy

    def tick(self, n=1):
        for _ in range(n):
            self.t += 1.0
            self.sup.tick()

    def state(self):
        return self.lay.read_state()


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def test_trainer_profile():
    assert get("trainer") is TRAINER and get(DETECTOR) is DETECTOR
    with pytest.raises(ValueError):
        get("camera")
    assert TRAINER.app == "app.main:app" and TRAINER.port == 8800 and TRAINER.health_path == "/api/train/health"
    assert TRAINER.required == ("app/__init__.py", "app/main.py") and TRAINER.version_const == "TRAINER_VERSION"
    assert swpkg.init_version('x = 1\nTRAINER_VERSION = "V7"\n', "trainer") == "V7"
    assert swpkg.init_version('TRAINER_VERSION = "V7"\n') is None                      # the detector constant by default
    assert swpkg.parse_version(swpkg.builtin_version(TRN, "trainer")) is not None        # the real TRAINER_VERSION is V<n>


def test_boot_switch_commit_and_revert(rig):
    assert rig.sup.builtin_version == "V2" and rig.sup.port == 8800 and rig.sup.stop_timeout_s == 20
    rig.install("V3")
    rig.sup.boot()
    assert rig.sup.running == "builtin" and rig.procs[-1].root == rig.builtin
    rig.lay.write_request("V3")
    rig.tick()
    assert rig.procs[0].terminated and rig.sup.running == "V3" and rig.state()["pending"] == "V3"
    rig.tick(n=11)
    s = rig.state()
    assert s["current"] == "V3" and s["previous"] == "builtin" and s["pending"] is None
    rig.lay.write_request("builtin")
    rig.tick(n=12)
    assert rig.state()["current"] == "builtin" and rig.sup.running == "builtin"


def test_rollback_when_a_version_does_not_start(rig):
    rig.install("V3", healthy=False)
    rig.sup.boot()
    rig.lay.write_request("V3")
    rig.tick(n=62)
    s = rig.state()
    assert s["current"] == "builtin" and rig.sup.running == "builtin"
    assert s["last_failure"]["version"] == "V3" and "did not become healthy" in s["last_failure"]["reason"]


def test_detector_package_is_never_run_as_trainer(rig, tmp_path):
    """A (validly signed) detector package placed in the trainer's versions directory fails re-verification."""
    det = make_pkg(tmp_path / "det.zip", rig.key, "V3", kind="detector")
    dlay = swpkg.Layout(tmp_path / "other")
    dlay.install_zip(det, rig.pub, BASE)                              # fine for a detector
    rig.lay.ensure()
    shutil.copytree(dlay.versions / "V3", rig.lay.versions / "V3")
    rig.sup.boot()
    rig.lay.write_request("V3")
    rig.tick()
    s = rig.state()
    assert rig.sup.running == "builtin" and "detector package" in s["last_failure"]["reason"]
    with pytest.raises(swpkg.SoftwareError) as e:
        rig.lay.install_zip(det, rig.pub, BASE)
    assert e.value.code == "kind"


def test_child_env_and_cmd(rig):
    rig.install("V3")
    root = rig.lay.versions / "V3"
    env = rig.sup.child_env("V3", root)
    assert env["TRAINER_LAUNCHER"] == "1" and env["TRAINER_RUNNING"] == "V3" and env["TRAINER_BUILTIN_VERSION"] == "V2"
    assert env["TRAINER_BASE"] == BASE and env["TRAINER_WEB"] == str(root / "web") and env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(LAUNCHER.parent)
    assert "DETECTOR_LAUNCHER" not in env or os.environ.get("DETECTOR_LAUNCHER")
    cmd = rig.sup.child_cmd(root)
    assert cmd[1:4] == ["-m", "uvicorn", "app.main:app"] and cmd[cmd.index("--app-dir") + 1] == str(root)
    assert cmd[cmd.index("--port") + 1] == "8800" and "--timeout-graceful-shutdown" in cmd and "--ws-max-size" not in cmd


def test_from_env_selects_the_trainer(monkeypatch, tmp_path):
    k, pub = keypair()
    for n, v in {"LAUNCHER_MODULE": "trainer", "DATA_DIR": str(tmp_path / "d"), "TRAINER_BUILTIN_DIR": str(TRN),
                 "TRAINER_SOFTWARE_PUBKEY": pub, "TRAINER_BASE": "b-1", "TRAINER_PORT": "18800",
                 "TRAINER_SWITCH_TIMEOUT_S": "90", "TRAINER_STOP_TIMEOUT_S": "25"}.items():
        monkeypatch.setenv(n, v)
    monkeypatch.delenv("LAUNCHER_APP", raising=False)
    monkeypatch.delenv("LAUNCHER_UVICORN_ARGS", raising=False)
    sup = from_env()
    assert sup.module is TRAINER and sup.layout.root == tmp_path / "d" / "software" and sup.pub is not None
    assert sup.base == "b-1" and sup.port == 18800 and sup.switch_timeout_s == 90 and sup.stop_timeout_s == 25
    assert sup.builtin_version == swpkg.builtin_version(TRN, "trainer") and sup.app_target == "app.main:app"
    monkeypatch.setenv("LAUNCHER_APP", "x.y:z")
    monkeypatch.setenv("LAUNCHER_UVICORN_ARGS", "--log-level info")
    sup = from_env(module="trainer")
    assert sup.app_target == "x.y:z" and sup.uvicorn_args == ("--log-level", "info")
    monkeypatch.setenv("LAUNCHER_MODULE", "")
    monkeypatch.delenv("LAUNCHER_APP")
    monkeypatch.delenv("LAUNCHER_UVICORN_ARGS")
    assert from_env().module is DETECTOR                                     # default: the detector, as before


@pytest.mark.skipif(not (TRN / "Dockerfile").exists(), reason="needs the trainer source tree (not in the image's test stage)")
def test_trainer_base_id(tmp_path):
    b = compute_base(TRN, LAUNCHER, "trainer")
    assert b.startswith("py3.11.15-ul8.4.226-") and "-ort" not in b
    src = tmp_path / "src"
    src.mkdir()
    (src / "Dockerfile").write_bytes((TRN / "Dockerfile").read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert compute_base(src, LAUNCHER, "trainer") == b                       # line-ending independent
    (src / "Dockerfile").write_bytes((src / "Dockerfile").read_bytes() + b"RUN true\n")
    assert compute_base(src, LAUNCHER, "trainer") != b


def _tool():
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_package", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not TOOL.exists() or not (TRN / "Dockerfile").exists(), reason="needs the repository (tools/)")
def test_build_tool_packages_the_trainer(tmp_path):
    k, pub_b64 = keypair()
    out, m, pub = _tool().build(TRN, k, tmp_path / "dist", "notes", "trainer")
    assert out.name == f"yolo-cam-trainer-{m['version']}.zip" and m["kind"] == "trainer" and pub == pub_b64
    assert m["version"] == swpkg.builtin_version(TRN, "trainer") and m["requires_base"] == compute_base(TRN, LAUNCHER, "trainer")
    assert all(p.startswith(("app/", "web/")) and "__pycache__" not in p for p in m["files"])
    assert "app/main.py" in m["files"] and "app/software.py" in m["files"] and "web/system.js" in m["files"]
    assert swpkg.inspect_zip(out, swpkg.load_public_key(pub_b64), m["requires_base"], module="trainer")["version"] == m["version"]
    with pytest.raises(swpkg.SoftwareError):
        swpkg.inspect_zip(out, swpkg.load_public_key(pub_b64), m["requires_base"])     # not a detector package
    with zipfile.ZipFile(out) as z:
        assert not [n for n in z.namelist() if n.startswith(("launcher/", "tests/", "tools/"))]


@pytest.mark.skipif(not TOOL.exists(), reason="needs the repository (tools/)")
def test_build_tool_branch_rule_names_the_trainer_constant():
    level, msg = _tool().branch_check("V1", "V2", "TRAINER_VERSION")
    assert level == "error" and "TRAINER_VERSION" in msg and "V2" in msg


# ---------------- real child processes ----------------
def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class RealSup(Supervisor):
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
    sup = RealSup(r.data, r.builtin, r.pub_b64, BASE, port=free_port(), switch_timeout_s=15, grace_s=0.5, stop_timeout_s=5,
                  module="trainer")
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
