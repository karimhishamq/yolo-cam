"""Detector software package format + verification (launcher/swpkg.py) and the base id (launcher/base.py)."""
import shutil
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from launcher import swpkg
from launcher.base import compute_base
from launcher.swpkg import SoftwareError
from sw_helpers import BASE, keypair, make_pkg, manifest, tree

DET = Path(__file__).resolve().parent.parent
LAUNCHER = Path(swpkg.__file__).resolve().parent          # /app/launcher in the image, <repo>/launcher in a checkout


@pytest.fixture
def keys():
    k, pub_b64 = keypair()
    return k, swpkg.load_public_key(pub_b64)


def err(fn, code=None, match=None):
    with pytest.raises(SoftwareError) as e:
        fn()
    if code:
        assert e.value.code == code, str(e.value)
    if match:
        assert match in str(e.value), str(e.value)
    return e.value


def test_valid_package_inspect_install_verify(tmp_path, keys):
    k, pub = keys
    p = make_pkg(tmp_path / "p.zip", k, "V3", notes="hello")
    m = swpkg.inspect_zip(p, pub, BASE)
    assert m["version"] == "V3" and m["notes"] == "hello" and set(m["files"]) == {"app/__init__.py", "app/server.py", "web/index.html"}
    lay = swpkg.Layout(tmp_path / "data")
    assert lay.install_zip(p, pub, BASE)["version"] == "V3"
    vdir = lay.versions / "V3"
    assert sorted(x.name for x in vdir.iterdir()) == ["app", "manifest.json", "signature", "web"]
    assert swpkg.verify_dir(vdir, pub, BASE)["version"] == "V3"
    assert lay.installed() == ["V3"]
    assert not list(lay.versions.glob(".tmp-*"))
    # reinstall replaces the directory atomically
    assert lay.install_zip(p, pub, BASE)["version"] == "V3" and lay.installed() == ["V3"]


def test_signature_checks(tmp_path, keys):
    k, pub = keys
    other, _ = keypair()
    err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / "a.zip", other), pub), "signature")
    err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / "b.zip", k, sig=b"!!notbase64"), pub), "signature")
    err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / "c.zip", k, skip=("signature",)), pub), match="no signature")
    # manifest changed after signing (e.g. a file hash swapped) -> signature fails before anything else is trusted
    files = tree("V3")
    m = manifest(files, "V3")
    p = make_pkg(tmp_path / "d.zip", k, man=m)
    with zipfile.ZipFile(p) as z:
        members = {n: z.read(n) for n in z.namelist()}
    members["manifest.json"] = members["manifest.json"].replace(b"V3", b"V31")
    with zipfile.ZipFile(tmp_path / "e.zip", "w") as z:
        for n, d in members.items():
            z.writestr(n, d)
    err(lambda: swpkg.inspect_zip(tmp_path / "e.zip", pub), "signature")


def test_files_must_match_manifest(tmp_path, keys):
    k, pub = keys
    files = tree("V3")
    # file content differs from the signed hash
    bad = dict(files)
    m = manifest(files, "V3")
    bad["app/server.py"] = b"import os; os.system('evil')\n"
    err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / "a.zip", k, files=bad, man=m), pub), "hash")
    # extra file not in the manifest
    err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / "b.zip", k, extra={"app/evil.py": b"x"}), pub), "hash")
    # missing file
    err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / "c.zip", k, skip=("web/index.html",)), pub), "hash")
    # required files
    f2 = {"app/__init__.py": files["app/__init__.py"], "web/index.html": b"x"}
    err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / "d.zip", k, files=f2), pub), match="app/server.py")


@pytest.mark.parametrize("name", ["../evil.py", "/abs.py", "app/../../x.py", "lib/x.py", "app\\x.py", "app/.hidden", "C:/x.py",
                                  "app/", "other.txt"])
def test_unsafe_or_unexpected_names(tmp_path, keys, name):
    k, pub = keys
    p = make_pkg(tmp_path / "p.zip", k, extra={name: b"x"})
    err(lambda: swpkg.inspect_zip(p, pub))


def test_symlink_encrypted_duplicate_and_caps(tmp_path, keys, monkeypatch):
    k, pub = keys
    p = make_pkg(tmp_path / "s.zip", k)
    with zipfile.ZipFile(p, "a") as z:
        zi = zipfile.ZipInfo("web/link.js")
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(zi, "/etc/passwd")
    err(lambda: swpkg.inspect_zip(p, pub), match="symlink")
    p = make_pkg(tmp_path / "e.zip", k)
    data = bytearray(p.read_bytes())                 # set the "encrypted" flag bit in the first central directory entry
    data[data.index(b"PK\x01\x02") + 8] |= 0x1
    p.write_bytes(bytes(data))
    err(lambda: swpkg.inspect_zip(p, pub), match="encrypted")
    p = make_pkg(tmp_path / "d.zip", k)
    with pytest.warns(UserWarning):
        with zipfile.ZipFile(p, "a") as z:
            z.writestr("web/index.html", "again")
    err(lambda: swpkg.inspect_zip(p, pub), match="duplicate")
    monkeypatch.setattr(swpkg, "MAX_TOTAL", 50)
    err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / "big.zip", k), pub), match="larger")
    monkeypatch.setattr(swpkg, "MAX_FILES", 1)
    err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / "many.zip", k), pub), match="more than")
    err(lambda: swpkg.inspect_zip(tmp_path / "missing.zip", pub), match="not a valid zip")


def test_version_and_base(tmp_path, keys):
    k, pub = keys
    files = tree("V3")
    files["app/__init__.py"] = b'DETECTOR_VERSION = "V29"\n'
    err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / "v.zip", k, "V3", files=files), pub), "version")
    for bad in ("1.3.0", "v3", "V03"):                                  # legacy semver / wrong spelling: refused even if signed
        err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / f"s{bad}.zip", k, bad, files=tree(bad)), pub), "version")
    err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / "b.zip", k, "V3", base="other"), pub, BASE), "base",
        "needs a new detector installation")
    assert swpkg.inspect_zip(make_pkg(tmp_path / "ok.zip", k, "V3", base="other"), pub)["requires_base"] == "other"   # base=None: not checked


def test_verify_dir_detects_tampering(tmp_path, keys):
    k, pub = keys
    lay = swpkg.Layout(tmp_path / "data")
    lay.install_zip(make_pkg(tmp_path / "p.zip", k, "V3"), pub, BASE)
    v = lay.versions / "V3"
    snap = tmp_path / "snap"
    shutil.copytree(v, snap)

    def reset():
        shutil.rmtree(v)
        shutil.copytree(snap, v)
    (v / "app" / "server.py").write_text("evil = 1\n")
    err(lambda: swpkg.verify_dir(v, pub, BASE), "hash", "modified")
    reset()
    (v / "app" / "extra.py").write_text("x")
    err(lambda: swpkg.verify_dir(v, pub, BASE), "hash")
    reset()
    (v / "app" / "__pycache__").mkdir()
    (v / "app" / "__pycache__" / "server.cpython-311.pyc").write_bytes(b"\0")
    err(lambda: swpkg.verify_dir(v, pub, BASE), "hash")
    reset()
    (v / "notes.txt").write_text("x")
    err(lambda: swpkg.verify_dir(v, pub, BASE), "hash")
    reset()
    (v / "web" / "index.html").unlink()
    err(lambda: swpkg.verify_dir(v, pub, BASE), "hash")
    reset()
    err(lambda: swpkg.verify_dir(v, pub, "another-base"), "base")
    other, other_pub = keypair()
    err(lambda: swpkg.verify_dir(v, swpkg.load_public_key(other_pub), BASE), "signature")
    shutil.copytree(v, lay.versions / "V4")                 # right content, wrong directory name
    err(lambda: swpkg.verify_dir(lay.versions / "V4", pub, BASE), "version")
    assert swpkg.verify_dir(v, pub, BASE)["version"] == "V3"


def test_keys_and_versions():
    err(lambda: swpkg.load_public_key("not base64!"), "key")
    err(lambda: swpkg.load_public_key("AAAA"), "key")
    assert swpkg.version_key("V10") > swpkg.version_key("V9") > swpkg.version_key("V1") > swpkg.version_key("builtin")
    assert sorted(["V10", "V9", "builtin", "1.2.1", "V2", None, "V1"], key=swpkg.version_key)[3:] == ["V1", "V2", "V9", "V10"]
    assert swpkg.init_version('x = 1\r\nDETECTOR_VERSION = "V2"\r\n') == "V2"
    assert swpkg.builtin_version(DET) == swpkg.init_version((DET / "app" / "__init__.py").read_text())
    assert swpkg.parse_version(swpkg.builtin_version(DET)) is not None      # the real DETECTOR_VERSION is a V<n> name


@pytest.mark.parametrize("v", ["V1", "V2", "V10", "V99", "V9999"])
def test_version_names_accepted(v):
    assert swpkg.parse_version(v) == (int(v[1:]),) and swpkg.valid_target(v)
    assert swpkg.Layout("/data").vdir(v).name == v


@pytest.mark.parametrize("v", ["v1", "V0", "V01", "V1.2", "1.2.0", "V10000", "V", "1", "V-1", "V 1", " V1", "V1 ", "V1\n",
                               "V\u0661", "VV1", "builtin2", "", None, 1, ["V1"]])
def test_version_names_rejected(v):
    assert swpkg.parse_version(v) is None and swpkg.version_key(v) == (-1,) and not swpkg.valid_target(v)
    err(lambda: swpkg.Layout("/data").vdir(v), "version")


def test_state_and_request_files(tmp_path):
    lay = swpkg.Layout(tmp_path)
    assert lay.read_state() == swpkg.default_state()
    lay.write_state({"current": "../../etc", "previous": "V2", "pending": 5, "failures": "x"})
    s = lay.read_state()
    assert s["current"] == "builtin" and s["previous"] == "V2" and s["pending"] is None and s["failures"] == []
    lay.write_state({"current": "1.2.2", "previous": "1.2.1", "pending": "1.2.1"})        # legacy x.y.z names
    s = lay.read_state()
    assert s["current"] == "builtin" and s["previous"] is None and s["pending"] is None
    err(lambda: lay.write_request("1.2.1"), "version")
    assert lay.take_request() is None
    lay.write_request("V3")
    assert lay.read_request()["target"] == "V3"
    assert lay.take_request()["target"] == "V3" and not lay.request_path.exists()
    lay.request_path.write_text('{"target": "../x"}')
    assert lay.take_request() is None and not lay.request_path.exists()
    err(lambda: lay.write_request("nope"), "version")
    err(lambda: lay.vdir("../1.2.3"), "version")


@pytest.mark.skipif(not (DET / "Dockerfile").exists(), reason="needs the detector source tree (not in the image's test stage)")
def test_base_id_derived_and_line_ending_independent(tmp_path):
    b = compute_base(DET)
    assert b.startswith("py3.11") and "-ort1.20.1-" in b and "-ul8.4.226-" in b
    src = tmp_path / "src"
    (src / "launcher").mkdir(parents=True)
    for n in ("Dockerfile", "requirements.txt", "requirements-teach.txt"):
        (src / n).write_bytes((DET / n).read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    for p in LAUNCHER.glob("*.py"):
        (src / "launcher" / p.name).write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
    assert compute_base(src) == b
    (src / "requirements.txt").write_bytes((src / "requirements.txt").read_bytes() + b"newlib==1.0\n")
    assert compute_base(src) != b


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_verify_dir_refuses_symlinks(tmp_path, keys):
    k, pub = keys
    lay = swpkg.Layout(tmp_path / "data")
    lay.install_zip(make_pkg(tmp_path / "p.zip", k, "V3"), pub, BASE)
    v = lay.versions / "V3"
    (v / "web" / "index.html").unlink()
    (v / "web" / "index.html").symlink_to(tmp_path / "p.zip")
    err(lambda: swpkg.verify_dir(v, pub, BASE), "hash")


TOOL = DET.parent / "tools" / "build_detector_package.py"


@pytest.mark.skipif(not TOOL.exists() or not (DET / "Dockerfile").exists(), reason="needs the repository (tools/)")
def test_build_tool_packages_the_working_tree(tmp_path, keys):
    """tools/build_detector_package.py builds a package from detector/app + detector/web that a detector accepts."""
    import importlib.util
    k, pub = keys
    spec = importlib.util.spec_from_file_location("build_detector_package", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out, m, pub_b64 = mod.build(DET, k, tmp_path / "dist", "notes")
    assert m["version"] == swpkg.builtin_version(DET) and m["requires_base"] == compute_base(DET)
    assert all(p.startswith(("app/", "web/")) and "__pycache__" not in p for p in m["files"])
    assert "web/system.js" in m["files"] and "app/software.py" in m["files"]
    assert swpkg.inspect_zip(out, swpkg.load_public_key(pub_b64), compute_base(DET))["version"] == m["version"]
    with zipfile.ZipFile(out) as z:
        assert not [n for n in z.namelist() if n.startswith(("launcher/", "tests/"))]


def test_installed_ignores_legacy_directories(tmp_path, keys):
    k, pub = keys
    lay = swpkg.Layout(tmp_path / "data")
    for v in ("V9", "V10", "V2"):
        lay.install_zip(make_pkg(tmp_path / f"{v}.zip", k, v), pub, BASE)
    for legacy in ("1.2.1", "1.2.2", "v3", "V03"):
        (lay.versions / legacy).mkdir()
    assert lay.installed() == ["V10", "V9", "V2"]                                  # numeric order, legacy ignored
    err(lambda: lay.remove("1.2.1"), "version")
    assert (lay.versions / "1.2.1").is_dir()


def _tool():
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_detector_package", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.skipif(not TOOL.exists(), reason="needs the repository (tools/)")
def test_build_tool_branch_check_rules():
    bc = _tool().branch_check
    assert bc("V2", "V2") == ("ok", None)
    level, msg = bc("V1", "V2")
    assert level == "error" and "V2" in msg and "V1" in msg and "--allow-branch-mismatch" in msg
    assert bc("V10", "V1")[0] == "error"
    for branch in ("main", "feature/x", "v2", "V02", "release-V2", "1.2.0"):           # not a version branch: warn, build
        level, msg = bc("V2", branch)
        assert level == "warn" and branch in msg, branch
    level, msg = bc("V2", None)                                                         # no git / detached HEAD
    assert level == "warn" and "V2" in msg


def _git(cwd, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args], cwd=cwd,
                          capture_output=True, text=True, check=True)


@pytest.mark.skipif(not TOOL.exists() or not (DET / "Dockerfile").exists(), reason="needs the repository (tools/)")
@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_build_tool_refuses_other_version_branch(tmp_path, keys):
    """A temp git repo with a detector tree saying V2: built on branch V2 (ok), refused on branch V3 unless
    --allow-branch-mismatch, built with a warning on 'main'."""
    from cryptography.hazmat.primitives import serialization as ser
    mod = _tool()
    k, _ = keys
    repo = tmp_path / "repo"
    det = repo / "detector"
    for name in ("app", "web"):
        shutil.copytree(DET / name, det / name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(LAUNCHER, repo / "launcher", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "BASE"))   # shared, repo root
    for name in ("Dockerfile", "requirements.txt", "requirements-teach.txt"):
        shutil.copy2(DET / name, det / name)
    init = det / "app" / "__init__.py"
    init.write_text(swpkg.INIT_VERSION_RE.sub('DETECTOR_VERSION = "V2"', init.read_text(encoding="utf-8")), encoding="utf-8")
    keyfile = tmp_path / "k.pem"
    keyfile.write_bytes(k.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption()))
    _git(repo, "init", "-q", "-b", "V2")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "x")
    assert mod.git_branch(det) == "V2"
    args = ["--key", str(keyfile), "--detector", str(det), "--out", str(tmp_path / "dist")]
    assert mod.main(args) == 0 and (tmp_path / "dist" / "yolo-cam-detector-V2.zip").is_file()
    _git(repo, "checkout", "-q", "-b", "V3")
    with pytest.raises(SystemExit) as e:
        mod.main(args)
    assert "refusing to build" in str(e.value.code) and "V3" in str(e.value.code)
    assert mod.main(args + ["--allow-branch-mismatch"]) == 0
    _git(repo, "checkout", "-q", "-b", "main")
    assert mod.main(args) == 0
    _git(repo, "checkout", "-q", "--detach")
    assert mod.git_branch(det) is None and mod.main(args) == 0
    assert mod.git_branch(tmp_path / "does-not-exist") is None                         # git cannot run there: never raises


def test_packages_of_another_kind_are_refused(tmp_path, keys):
    """The shared launcher accepts only its own module's packages: a (validly signed) trainer package never installs on a
    detector, and a detector package never on a trainer."""
    k, pub = keys
    files = {"app/__init__.py": b'TRAINER_VERSION = "V3"\n', "app/main.py": b"app = None\n", "web/index.html": b"<html></html>"}
    tp = make_pkg(tmp_path / "t.zip", k, "V3", files=files, man={**manifest(files, "V3"), "kind": "trainer"})
    e = err(lambda: swpkg.inspect_zip(tp, pub, BASE), "kind")
    assert "trainer package" in str(e)
    err(lambda: swpkg.Layout(tmp_path / "d").install_zip(tp, pub, BASE), "kind")
    assert swpkg.inspect_zip(tp, pub, BASE, module="trainer")["kind"] == "trainer"
    dp = make_pkg(tmp_path / "d.zip", k, "V3")
    err(lambda: swpkg.inspect_zip(dp, pub, BASE, module="trainer"), "kind")
    lay = swpkg.Layout(tmp_path / "t", "trainer")
    assert lay.install_zip(tp, pub, BASE)["version"] == "V3" and lay.installed() == ["V3"]
    shutil.copytree(lay.versions / "V3", tmp_path / "x" / "V3")
    err(lambda: swpkg.verify_dir(tmp_path / "x" / "V3", pub, BASE), "kind")        # detector re-verification refuses it
