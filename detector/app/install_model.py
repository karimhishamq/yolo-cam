"""Installer for custom model packages: CLI for support staff, and the one code path also used by the (temporary,
flag-gated: DETECTOR_ALLOW_IMPORT) HTTP import endpoint POST /api/detect/models/import of the server.

Run inside the detector container (the registry lives in its own volume, DETECTOR_DATA, default /data):
  docker exec -i yolo-cam-detector python -m app.install_model - < model-package.zip      # package on stdin
  docker exec yolo-cam-detector python -m app.install_model /data/incoming/pkg.zip [--replace]
  docker exec yolo-cam-detector python -m app.install_model --list
  docker exec yolo-cam-detector python -m app.install_model --remove <id>
The running server picks up installs/removals by itself (no restart).

Install = validate everything in a staging dir next to the registry, then one rename, so the server never sees a
half-installed model. Rejected: non-zip, unexpected files (e.g. best.pt, images, folders), unsafe paths, encrypted or
oversized members, bad manifest, sha256 mismatch, ONNX that does not load/run, classes/imgsz/task not matching the ONNX.

Remote model updates (app.updates: "Update available -> Update now", and switching to an older release) download the
package from the update server and call install() with source="update" and extra={key, release, ...}; the UI import
button / endpoint stays as a temporary fallback (switch off with DETECTOR_ALLOW_IMPORT=0).
TODO(signing): verify the package signature (e.g. a detached manifest signature against a pinned public key) in
validate_package() BEFORE anything is extracted; reject unsigned packages once signing is rolled out.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

from .package import ID_RE, PackageError, check_onnx_matches, inspect_onnx, validate_manifest
from .registry import Registry

ALLOWED = {"model.onnx": 1024 << 20, "manifest.json": 1 << 20}   # member -> max uncompressed bytes
CHECKPOINT_EXT = (".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".bin", ".safetensors")
STALE_S = 3600


def data_dir() -> Path:
    return Path(os.environ.get("DETECTOR_DATA", "/data"))


def models_dir(data=None) -> Path:
    return Path(data or data_dir()) / "models"


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z"


def _check_members(zf):
    seen = set()
    for info in zf.infolist():
        n = info.filename
        parts = n.replace("\\", "/").split("/")
        if n.startswith(("/", "\\")) or ".." in parts or ":" in n or "\\" in n or "\x00" in n:
            raise PackageError(f"unsafe path in package: {n!r}")
        if n.lower().endswith(CHECKPOINT_EXT):
            raise PackageError(f"{n!r}: checkpoints/pickles are not accepted - a package carries model.onnx only")
        if n not in ALLOWED:
            raise PackageError(f"unexpected entry in package: {n!r} (only model.onnx and manifest.json at the zip root)")
        if n in seen:
            raise PackageError(f"duplicate entry in package: {n!r}")
        if info.flag_bits & 0x1:
            raise PackageError(f"{n!r} is encrypted")
        if info.file_size > ALLOWED[n]:
            raise PackageError(f"{n!r} is too large ({info.file_size} bytes)")
        seen.add(n)
    for n in ALLOWED:
        if n not in seen:
            raise PackageError(f"package has no {n}")


def _extract(zf, name, dest: Path) -> str:
    """Stream one member to dest with a hard size cap (zip bombs lie in their headers). Returns sha256."""
    h, total, cap = hashlib.sha256(), 0, ALLOWED[name]
    with zf.open(name) as src, open(dest, "wb") as out:
        for b in iter(lambda: src.read(1 << 20), b""):
            total += len(b)
            if total > cap:
                raise PackageError(f"{name!r} is too large")
            h.update(b)
            out.write(b)
        out.flush()
        os.fsync(out.fileno())
    return h.hexdigest()


def validate_package(zip_path, stage: Path, loader=None) -> dict:
    """Extract + validate into `stage` (an empty dir). Returns the normalised manifest. Raises PackageError."""
    # TODO(signing): signature check goes here, before any member is read.
    try:
        zf = zipfile.ZipFile(zip_path)
    except (zipfile.BadZipFile, OSError) as e:
        raise PackageError(f"not a valid zip file: {e}") from None
    with zf:
        _check_members(zf)
        try:
            raw = zf.read("manifest.json")
            manifest = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as e:
            raise PackageError(f"manifest.json is not valid JSON: {e}") from None
        except zipfile.BadZipFile as e:
            raise PackageError(f"corrupt zip: {e}") from None
        manifest = validate_manifest(manifest)
        try:
            sha = _extract(zf, "model.onnx", stage / "model.onnx")
        except zipfile.BadZipFile as e:
            raise PackageError(f"corrupt zip: {e}") from None
    if sha != manifest["sha256"]:
        raise PackageError("sha256 of model.onnx does not match the manifest (corrupt or tampered package)")
    check_onnx_matches(manifest, inspect_onnx(stage / "model.onnx"))
    # finally prove it runs exactly the way the server will run it (letterbox size, warm-up inference)
    if loader is None:
        from .detector import Detector as loader
    try:
        det = loader(str(stage / "model.onnx"), list(manifest["classes"]), 1)
        img = __import__("numpy").zeros((48, 64, 3), "uint8")
        det.detect(img, 0.5)
    except PackageError:
        raise
    except Exception as e:  # noqa: BLE001
        raise PackageError(f"model.onnx failed a test inference: {e}") from None
    with open(stage / "manifest.json", "wb") as f:
        f.write(raw)
    return manifest


def _cleanup_stale(root: Path):
    try:
        for d in root.iterdir():
            if d.name.startswith((".tmp-", ".old-")) and time.time() - d.stat().st_mtime > STALE_S:
                if d.is_dir():
                    shutil.rmtree(d, ignore_errors=True)
                else:
                    d.unlink()
    except OSError:
        pass


def install(zip_path, root=None, replace=False, loader=None, source="cli", extra=None) -> dict:
    """Validate and install one package into the registry at `root` (default <DETECTOR_DATA>/models).
    `extra` is recorded in install.json (the update client stores key / release / rollback_from there)."""
    root = Path(root) if root else models_dir()
    root.mkdir(parents=True, exist_ok=True)
    _cleanup_stale(root)
    stage = root / f".tmp-{uuid.uuid4().hex[:12]}"     # same filesystem as the target => rename is atomic
    stage.mkdir()
    try:
        m = validate_package(zip_path, stage, loader)
        target = root / m["id"]
        info = {**(extra or {}), "installed": now_iso(), "installed_ns": time.time_ns(), "sha256": m["sha256"], "source": source}
        with open(stage / "install.json", "w", encoding="utf-8") as f:
            json.dump(info, f)
        old = None
        if target.exists():
            if not replace:
                raise PackageError(f"model {m['id']!r} is already installed (use --replace to overwrite it)")
            old = root / f".old-{m['id']}-{uuid.uuid4().hex[:8]}"
            os.rename(target, old)                       # brief window without this id; readers simply don't list it
        os.rename(stage, target)
        stage = None
        if old:
            shutil.rmtree(old, ignore_errors=True)
        return {**m, **info}
    finally:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)


def remove(mid, root=None) -> None:
    root = Path(root) if root else models_dir()
    if not isinstance(mid, str) or not ID_RE.match(mid) or not (root / mid).is_dir():   # broken installs can be removed too
        raise PackageError(f"model {mid!r} is not installed")
    trash = root / f".old-{mid}-{uuid.uuid4().hex[:8]}"
    os.rename(root / mid, trash)                         # disappears from listings atomically, then delete
    shutil.rmtree(trash, ignore_errors=True)


def list_installed(root=None) -> list:
    return Registry(Path(root) if root else models_dir()).list()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.install_model", description="Install / list / remove custom model packages (support only).")
    ap.add_argument("package", nargs="?", help="package .zip to install, or - to read it from stdin")
    ap.add_argument("--replace", action="store_true", help="overwrite an installed model with the same id")
    ap.add_argument("--list", action="store_true", help="list installed custom models")
    ap.add_argument("--remove", metavar="ID", help="remove an installed custom model")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    a = ap.parse_args(argv)
    if sum(bool(x) for x in (a.package, a.list, a.remove)) != 1:
        ap.error("give exactly one of: PACKAGE, --list, --remove ID")
    try:
        if a.list:
            rows = [{k: e.get(k) for k in ("id", "name", "version", "classes", "imgsz", "task", "installed")} for e in list_installed()]
            if a.json:
                print(json.dumps(rows, indent=1))
            else:
                for r in rows or []:
                    print(f"{r['id']}\t{r['name']}\tv{r['version']}\t{r['imgsz']}px\t{len(r['classes'])} classes\tinstalled {r['installed']}")
                if not rows:
                    print("no custom models installed")
            return 0
        if a.remove:
            remove(a.remove)
            print(json.dumps({"removed": a.remove}) if a.json else f"removed {a.remove}")
            return 0
        if a.package == "-":
            # stdin -> temp file in the data dir (the rootfs is read-only; /tmp is a small tmpfs)
            root = models_dir()
            root.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".tmp-upload-", suffix=".zip", dir=root)
            try:
                with os.fdopen(fd, "wb") as f:
                    shutil.copyfileobj(sys.stdin.buffer, f, 1 << 20)
                m = install(tmp, replace=a.replace)
            finally:
                os.unlink(tmp)
        else:
            m = install(a.package, replace=a.replace)
        out = {k: m.get(k) for k in ("id", "name", "version", "classes", "imgsz", "task", "installed")}
        print(json.dumps({"installed": out}) if a.json else f"installed {out['id']} ({out['name']} v{out['version']}, {len(out['classes'])} classes, {out['imgsz']} px)")
        return 0
    except PackageError as e:
        print(json.dumps({"error": str(e)}) if a.json else f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
