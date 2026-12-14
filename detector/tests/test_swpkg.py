"""Detector software package format + verification (launcher/swpkg.py) and the base id (launcher/base.py)."""
import shutil
import stat
import sys
import zipfile
from pathlib import Path

import pytest

from launcher import swpkg
from launcher.base import compute_base
from launcher.swpkg import SoftwareError
from sw_helpers import BASE, keypair, make_pkg, manifest, tree

DET = Path(__file__).resolve().parent.parent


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
    p = make_pkg(tmp_path / "p.zip", k, "1.3.0", notes="hello")
    m = swpkg.inspect_zip(p, pub, BASE)
    assert m["version"] == "1.3.0" and m["notes"] == "hello" and set(m["files"]) == {"app/__init__.py", "app/server.py", "web/index.html"}
    lay = swpkg.Layout(tmp_path / "data")
    assert lay.install_zip(p, pub, BASE)["version"] == "1.3.0"
    vdir = lay.versions / "1.3.0"
    assert sorted(x.name for x in vdir.iterdir()) == ["app", "manifest.json", "signature", "web"]
    assert swpkg.verify_dir(vdir, pub, BASE)["version"] == "1.3.0"
    assert lay.installed() == ["1.3.0"]
    assert not list(lay.versions.glob(".tmp-*"))
    # reinstall replaces the directory atomically
    assert lay.install_zip(p, pub, BASE)["version"] == "1.3.0" and lay.installed() == ["1.3.0"]


def test_signature_checks(tmp_path, keys):
    k, pub = keys
    other, _ = keypair()
    err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / "a.zip", other), pub), "signature")
    err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / "b.zip", k, sig=b"!!notbase64"), pub), "signature")
    err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / "c.zip", k, skip=("signature",)), pub), match="no signature")
    # manifest changed after signing (e.g. a file hash swapped) -> signature fails before anything else is trusted
    files = tree("1.3.0")
    m = manifest(files, "1.3.0")
    p = make_pkg(tmp_path / "d.zip", k, man=m)
    with zipfile.ZipFile(p) as z:
        members = {n: z.read(n) for n in z.namelist()}
    members["manifest.json"] = members["manifest.json"].replace(b"1.3.0", b"1.3.1")
    with zipfile.ZipFile(tmp_path / "e.zip", "w") as z:
        for n, d in members.items():
            z.writestr(n, d)
    err(lambda: swpkg.inspect_zip(tmp_path / "e.zip", pub), "signature")


def test_files_must_match_manifest(tmp_path, keys):
    k, pub = keys
    files = tree("1.3.0")
    # file content differs from the signed hash
    bad = dict(files)
    m = manifest(files, "1.3.0")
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
    files = tree("1.3.0")
    files["app/__init__.py"] = b'DETECTOR_VERSION = "1.2.9"\n'
    err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / "v.zip", k, "1.3.0", files=files), pub), "version")
    err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / "s.zip", k, "1.3", files=tree("1.3")), pub), "version")
    err(lambda: swpkg.inspect_zip(make_pkg(tmp_path / "b.zip", k, "1.3.0", base="other"), pub, BASE), "base",
        "needs a new detector installation")
    assert swpkg.inspect_zip(make_pkg(tmp_path / "ok.zip", k, "1.3.0", base="other"), pub)["requires_base"] == "other"   # base=None: not checked


def test_verify_dir_detects_tampering(tmp_path, keys):
    k, pub = keys
    lay = swpkg.Layout(tmp_path / "data")
    lay.install_zip(make_pkg(tmp_path / "p.zip", k, "1.3.0"), pub, BASE)
    v = lay.versions / "1.3.0"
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
    shutil.copytree(v, lay.versions / "1.4.0")                 # right content, wrong directory name
    err(lambda: swpkg.verify_dir(lay.versions / "1.4.0", pub, BASE), "version")
    assert swpkg.verify_dir(v, pub, BASE)["version"] == "1.3.0"


def test_keys_and_versions():
    err(lambda: swpkg.load_public_key("not base64!"), "key")
    err(lambda: swpkg.load_public_key("AAAA"), "key")
    assert swpkg.parse_version("1.10.0") == (1, 10, 0) and swpkg.parse_version("01.2.3") is None and swpkg.parse_version("1.2") is None
    assert sorted(["1.10.0", "1.9.9", "builtin", "2.0.0"], key=swpkg.version_key) == ["builtin", "1.9.9", "1.10.0", "2.0.0"]
    assert swpkg.init_version('x = 1\r\nDETECTOR_VERSION = "1.2.0"\r\n') == "1.2.0"
    assert swpkg.builtin_version(DET) == swpkg.init_version((DET / "app" / "__init__.py").read_text())


def test_state_and_request_files(tmp_path):
    lay = swpkg.Layout(tmp_path)
    assert lay.read_state() == swpkg.default_state()
    lay.write_state({"current": "../../etc", "previous": "1.2.0", "pending": 5, "failures": "x"})
    s = lay.read_state()
    assert s["current"] == "builtin" and s["previous"] == "1.2.0" and s["pending"] is None and s["failures"] == []
    assert lay.take_request() is None
    lay.write_request("1.3.0")
    assert lay.read_request()["target"] == "1.3.0"
    assert lay.take_request()["target"] == "1.3.0" and not lay.request_path.exists()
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
    for p in (DET / "launcher").glob("*.py"):
        (src / "launcher" / p.name).write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
    assert compute_base(src) == b
    (src / "requirements.txt").write_bytes((src / "requirements.txt").read_bytes() + b"newlib==1.0\n")
    assert compute_base(src) != b


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges on Windows")
def test_verify_dir_refuses_symlinks(tmp_path, keys):
    k, pub = keys
    lay = swpkg.Layout(tmp_path / "data")
    lay.install_zip(make_pkg(tmp_path / "p.zip", k, "1.3.0"), pub, BASE)
    v = lay.versions / "1.3.0"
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
