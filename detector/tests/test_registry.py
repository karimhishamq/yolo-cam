"""Package validation, installer CLI and the custom model registry."""
import io
import json
import os
import zipfile

import pytest

from app import install_model as im
from app.package import PackageError, validate_manifest
from app.registry import ModelCache, Registry, is_custom_selector
from conftest import make_onnx, make_package, manifest_for


@pytest.fixture
def root(tmp_path):
    return tmp_path / "data" / "models"


def pkg(tmp_path, name="p.zip", **kw):
    return make_package(tmp_path / name, tmp_path, **kw)


def leftovers(root):
    return [p.name for p in root.iterdir() if p.name.startswith(".")] if root.exists() else []


# ---------------- valid install / list / remove ----------------
def test_valid_package_installs_atomically_and_lists(tmp_path, root):
    m = im.install(pkg(tmp_path), root=root)
    d = root / m["id"]
    assert sorted(os.listdir(d)) == ["install.json", "manifest.json", "model.onnx"]
    assert not leftovers(root)
    lst = Registry(root).list()
    assert [e["id"] for e in lst] == [m["id"]] and lst[0]["classes"] == ["bottle", "cup"] and lst[0]["imgsz"] == 480
    assert lst[0]["installed"].endswith("Z")
    with pytest.raises(PackageError, match="already installed"):
        im.install(pkg(tmp_path, "p2.zip"), root=root)
    im.install(pkg(tmp_path, "p3.zip", version="2"), root=root, replace=True)
    assert Registry(root).get(m["id"])["version"] == "2" and not leftovers(root)
    im.remove(m["id"], root=root)
    assert Registry(root).list() == [] and not leftovers(root)
    with pytest.raises(PackageError, match="not installed"):
        im.remove(m["id"], root=root)
    with pytest.raises(PackageError):
        im.remove("../x", root=root)


def test_detect_only_and_raw_head_packages(tmp_path, root):
    im.install(pkg(tmp_path, "a.zip", id="boxes", task="detect", onnx_kw={"seg": False}), root=root)
    im.install(pkg(tmp_path, "b.zip", id="raw", onnx_kw={"raw_nc": 2}), root=root)
    assert {e["id"] for e in Registry(root).list()} == {"boxes", "raw"}


# ---------------- rejected packages: nothing is installed ----------------
def _rejects(tmp_path, root, zpath, match):
    with pytest.raises(PackageError, match=match):
        im.install(zpath, root=root)
    assert Registry(root).list() == [] and not leftovers(root)


def test_bad_zip(tmp_path, root):
    p = tmp_path / "bad.zip"
    p.write_bytes(b"this is not a zip")
    _rejects(tmp_path, root, p, "not a valid zip")


def test_path_traversal_rejected(tmp_path, root):
    for evil in ("../model.onnx", "/etc/passwd", "sub/../../x", "..\\manifest.json", "C:/x"):
        p = pkg(tmp_path, "t.zip", extra={evil: b"x"})
        _rejects(tmp_path, root, p, "unsafe path")
    assert not (tmp_path / "data" / "model.onnx").exists()


def test_unexpected_files_and_checkpoints_rejected(tmp_path, root):
    _rejects(tmp_path, root, pkg(tmp_path, "pt.zip", extra={"best.pt": b"\x80\x02pickle"}), "checkpoints")
    _rejects(tmp_path, root, pkg(tmp_path, "pt2.zip", extra={"weights/model.pth": b"x"}), "checkpoints")
    _rejects(tmp_path, root, pkg(tmp_path, "img.zip", extra={"images/0.jpg": b"x"}), "unexpected entry")
    _rejects(tmp_path, root, pkg(tmp_path, "dir.zip", extra={"sub/": b""}), "unexpected entry")


def test_missing_members_rejected(tmp_path, root):
    _rejects(tmp_path, root, pkg(tmp_path, "nm.zip", skip=("manifest.json",)), "no manifest.json")
    _rejects(tmp_path, root, pkg(tmp_path, "no.zip", skip=("model.onnx",)), "no model.onnx")


def test_bad_manifest_rejected(tmp_path, root):
    _rejects(tmp_path, root, pkg(tmp_path, "j.zip", manifest="{not json"), "not valid JSON")
    _rejects(tmp_path, root, pkg(tmp_path, "s.zip", schema_version=2), "schema_version")
    _rejects(tmp_path, root, pkg(tmp_path, "i.zip", id="../evil"), "'id'")
    _rejects(tmp_path, root, pkg(tmp_path, "c.zip", classes=[]), "classes")


def test_sha_mismatch_rejected(tmp_path, root):
    _rejects(tmp_path, root, pkg(tmp_path, "h.zip", sha256="0" * 64), "sha256")


def test_class_mismatch_rejected(tmp_path, root):
    _rejects(tmp_path, root, pkg(tmp_path, "n.zip", classes=["bottle", "pen"]), "classes mismatch")
    _rejects(tmp_path, root, pkg(tmp_path, "r.zip", classes=["a", "b", "c"], onnx_kw={"raw_nc": 2, "names": None}), "classes mismatch")


def test_imgsz_and_task_mismatch_rejected(tmp_path, root):
    _rejects(tmp_path, root, pkg(tmp_path, "z.zip", imgsz=640), "imgsz mismatch")
    _rejects(tmp_path, root, pkg(tmp_path, "t.zip", task="segment", onnx_kw={"seg": False}), "segment")
    _rejects(tmp_path, root, pkg(tmp_path, "t2.zip", task="detect"), "does not match")


def test_onnx_that_does_not_load_rejected(tmp_path, root):
    junk = b"definitely not onnx"
    p = make_package(tmp_path / "x.zip", tmp_path, manifest=manifest_for(junk))
    with zipfile.ZipFile(p, "a") as z:      # replace model.onnx by junk with a matching sha
        pass
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("model.onnx", junk)
        z.writestr("manifest.json", json.dumps(manifest_for(junk)))
    p.write_bytes(buf.getvalue())
    _rejects(tmp_path, root, p, "does not load")


def test_manifest_validator_normalises():
    m = validate_manifest({"schema_version": 1, "id": "a", "name": " x ", "version": 3, "classes": ["a"], "imgsz": 320, "sha256": "a" * 64})
    assert m["version"] == "3" and m["name"] == "x" and m["task"] == "segment"
    for bad in ({"imgsz": True}, {"classes": ["a", "a"]}, {"metrics": []}, {"sha256": "A" * 64}, {"task": "pose"}):
        base = {"schema_version": 1, "id": "a", "name": "x", "version": "1", "classes": ["a"], "imgsz": 320, "sha256": "a" * 64}
        with pytest.raises(PackageError):
            validate_manifest({**base, **bad})


# ---------------- CLI ----------------
def test_cli_install_list_remove(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DETECTOR_DATA", str(tmp_path / "data"))
    p = pkg(tmp_path)
    assert im.main([str(p), "--json"]) == 0
    mid = json.loads(capsys.readouterr().out)["installed"]["id"]
    assert im.main(["--list", "--json"]) == 0
    assert [r["id"] for r in json.loads(capsys.readouterr().out)] == [mid]
    assert im.main([str(tmp_path / "missing.zip")]) == 2 and "error" in capsys.readouterr().err
    assert im.main(["--remove", mid]) == 0
    assert im.main(["--list"]) == 0 and "no custom models" in capsys.readouterr().out


def test_cli_install_from_stdin(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DETECTOR_DATA", str(tmp_path / "data"))
    data = pkg(tmp_path).read_bytes()

    class In:
        buffer = io.BytesIO(data)
    monkeypatch.setattr(im.sys, "stdin", In)
    assert im.main(["-"]) == 0
    root = tmp_path / "data" / "models"
    assert len(Registry(root).list()) == 1 and not leftovers(root)


# ---------------- registry / cache ----------------
def test_registry_ignores_broken_and_hidden_dirs(tmp_path, root):
    im.install(pkg(tmp_path), root=root)
    (root / ".tmp-123").mkdir()
    (root / "broken").mkdir()
    (root / "broken" / "manifest.json").write_text("{")
    assert [e["id"] for e in Registry(root).list()] == ["m20261210-120000-bottle"]
    assert Registry(root).get("broken") is None and Registry(root).get("../x") is None


def test_selector_and_alias(tmp_path, root):
    assert is_custom_selector("custom") and is_custom_selector("custom:m1")
    assert not is_custom_selector("custom:") and not is_custom_selector("custom:../x") and not is_custom_selector("fast")
    reg = Registry(root)
    assert reg.resolve("custom") is None
    im.install(pkg(tmp_path, "a.zip", id="a"), root=root)
    im.install(pkg(tmp_path, "b.zip", id="b"), root=root)
    assert reg.resolve("custom")["id"] == "b" and reg.resolve("custom:a")["id"] == "a" and reg.resolve("fast") is None


def test_cache_lru_reinstall_and_failed_load(tmp_path, root):
    loads = []

    class Fake:
        def __init__(self, path):
            self.path, self.names = path, None

    def loader(path, names, threads):
        loads.append(path)
        if "bad" in path:
            raise RuntimeError("corrupt")
        return Fake(path)
    for i in "abc":
        im.install(pkg(tmp_path, f"{i}.zip", id=i), root=root)
    reg, cache = Registry(root), ModelCache(loader, 1, size=2, retry_s=60)
    a = cache.get(reg.get("a"))
    assert cache.get(reg.get("a")) is a and len(loads) == 1 and a.names == ["bottle", "cup"]
    cache.get(reg.get("b")); cache.get(reg.get("c"))
    assert cache.loaded_ids() == ["b", "c"]                    # a evicted (LRU, size 2)
    im.install(pkg(tmp_path, "c2.zip", id="c", version="9"), root=root, replace=True)
    os.utime(root / "c" / "manifest.json", ns=(1, 10**18))       # distinct signature even on coarse clocks
    c2 = cache.get(reg.get("c"))
    assert len(loads) == 4 and cache.loaded_ids() == ["b", "c"] and c2.path.endswith("model.onnx")
    entry = dict(reg.get("a"), dir=str(tmp_path / "bad"), id="a-bad")
    for _ in range(3):
        with pytest.raises(RuntimeError):
            cache.get(entry)
    assert sum("bad" in p for p in loads) == 1                   # failed load is not retried in a storm
