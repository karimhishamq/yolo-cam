"""Structural check of a model package (zip: model.onnx + manifest.json), see docs/architecture.md.

The update server only checks what it can without onnxruntime: zip layout, safe member names, sizes, manifest fields,
and that sha256(model.onnx) matches the manifest. The detector repeats all of this AND the deep ONNX checks (loads it,
runs a test inference, compares classes/imgsz/task) when it installs the package - it never trusts the server's word.
The manifest rules mirror detector/app/package.py (modules share no code on purpose: each image is self-contained).

TODO(signing): once packages are signed, verify the signature here too (reject unsigned uploads), and let the detector
verify it against its pinned public key before extracting anything.
"""
import hashlib
import json
import re
import zipfile

SCHEMA_VERSION = 1
ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
TASKS = ("segment", "detect")
MAX_CLASSES = 1000
MEMBERS = {"model.onnx": 1024 << 20, "manifest.json": 1 << 20}     # member -> max uncompressed bytes


class PackageError(Exception):
    """Invalid package. The message is returned to the publisher as-is."""


def _str(m, key, lo, hi):
    v = m.get(key)
    if isinstance(v, (int, float)) and not isinstance(v, bool) and key == "version":
        v = str(v)
    if not isinstance(v, str) or not lo <= len(v.strip()) <= hi:
        raise PackageError(f"manifest: '{key}' must be a string of {lo}-{hi} characters")
    return v.strip()


def validate_manifest(m) -> dict:
    if not isinstance(m, dict):
        raise PackageError("manifest.json must contain a JSON object")
    if m.get("schema_version") != SCHEMA_VERSION:
        raise PackageError(f"manifest: unsupported schema_version {m.get('schema_version')!r} (expected {SCHEMA_VERSION})")
    out = dict(m)
    if not isinstance(m.get("id"), str) or not ID_RE.match(m["id"]):
        raise PackageError("manifest: 'id' must match [A-Za-z0-9][A-Za-z0-9._-]{0,79}")
    out["name"] = _str(m, "name", 1, 80)
    out["version"] = _str(m, "version", 1, 40)
    cls = m.get("classes")
    if not isinstance(cls, list) or not 1 <= len(cls) <= MAX_CLASSES:
        raise PackageError(f"manifest: 'classes' must be a list of 1-{MAX_CLASSES} names")
    if not all(isinstance(c, str) and 1 <= len(c.strip()) <= 100 for c in cls):
        raise PackageError("manifest: every class name must be a non-empty string (max 100 characters)")
    if len(set(cls)) != len(cls):
        raise PackageError("manifest: duplicate class names")
    imgsz = m.get("imgsz")
    if not isinstance(imgsz, int) or isinstance(imgsz, bool) or not 32 <= imgsz <= 4096:
        raise PackageError("manifest: 'imgsz' must be an integer 32..4096")
    if m.get("task", "segment") not in TASKS:
        raise PackageError(f"manifest: 'task' must be one of {TASKS}")
    out["task"] = m.get("task", "segment")
    if not isinstance(m.get("sha256"), str) or not SHA_RE.match(m["sha256"]):
        raise PackageError("manifest: 'sha256' must be the lowercase hex SHA-256 of model.onnx")
    return out


def _check_members(zf):
    seen = set()
    for info in zf.infolist():
        n = info.filename
        parts = n.replace("\\", "/").split("/")
        if n.startswith(("/", "\\")) or ".." in parts or ":" in n or "\\" in n or "\x00" in n:
            raise PackageError(f"unsafe path in package: {n!r}")
        if n not in MEMBERS:
            raise PackageError(f"unexpected entry in package: {n!r} (only model.onnx and manifest.json at the zip root)")
        if n in seen:
            raise PackageError(f"duplicate entry in package: {n!r}")
        if info.flag_bits & 0x1:
            raise PackageError(f"{n!r} is encrypted")
        if info.file_size > MEMBERS[n]:
            raise PackageError(f"{n!r} is too large ({info.file_size} bytes)")
        seen.add(n)
    for n in MEMBERS:
        if n not in seen:
            raise PackageError(f"package has no {n}")


def inspect_package(path) -> dict:
    """Validate the zip at `path`. Returns the normalised manifest plus 'onnx_bytes' (real size). Raises PackageError."""
    try:
        zf = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as e:
        raise PackageError(f"not a valid zip file: {e}") from None
    try:
        with zf:
            _check_members(zf)
            try:
                man = json.loads(zf.read("manifest.json").decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as e:
                raise PackageError(f"manifest.json is not valid JSON: {e}") from None
            man = validate_manifest(man)
            h, total, cap = hashlib.sha256(), 0, MEMBERS["model.onnx"]
            with zf.open("model.onnx") as src:            # stream with a hard cap: zip headers can lie
                for b in iter(lambda: src.read(1 << 20), b""):
                    total += len(b)
                    if total > cap:
                        raise PackageError("'model.onnx' is too large")
                    h.update(b)
    except (zipfile.BadZipFile, EOFError, OSError) as e:
        raise PackageError(f"corrupt zip: {e}") from None
    if h.hexdigest() != man["sha256"]:
        raise PackageError("sha256 of model.onnx does not match the manifest (corrupt or tampered package)")
    man["onnx_bytes"] = total
    return man
