"""Detector SOFTWARE packages on the update server: structural check + storage. See docs/architecture.md, "Detector
software updates". The rules mirror detector/launcher/swpkg.py (modules share no code on purpose).

The update server never holds the company's private signing key. It checks that a package is well-formed and carries a
`signature` file; if UPDATE_SOFTWARE_PUBKEY (the company's public key, base64 raw 32 bytes) is set it also verifies the
signature and rejects packages not signed by the company. The DETECTOR always verifies the signature itself (it trusts
neither the server nor the transport).

Storage (own volume):
  software/<V<n>>/package.zip       the package exactly as published
  software/<V<n>>/release.json      version, requires_base, created, notes, customers, published, package_sha256,
                                     package_bytes, files, signature_verified
Staged under software/.tmp-* and renamed into place; unpublish renames to .del-* first.
"""
import base64
import binascii
import hashlib
import json
import os
import re
import shutil
import stat
import threading
import uuid
import zipfile
from pathlib import Path

SCHEMA_VERSION = 1
MAX_TOTAL = 50 << 20
MAX_FILES = 5000
MAX_MANIFEST = 1 << 20
MAX_SIGNATURE = 1024
PATH_RE = re.compile(r"^(app|web)(/[A-Za-z0-9_][A-Za-z0-9._-]{0,99}){1,8}$")
# Detector versions are named like the git branch they are built from: "V" + 1..9999 (V1, V2 ... V10), no leading zeros,
# ordered by the number (mirrors detector/launcher/swpkg.py). Directories with other names (e.g. legacy x.y.z) are ignored.
VERSION_RE = re.compile(r"^V([1-9][0-9]{0,3})\Z")
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
INIT_VERSION_RE = re.compile(r"""^DETECTOR_VERSION\s*=\s*["']([^"'\r\n]+)["']\s*$""", re.M)


class SoftwarePackageError(Exception):
    """Invalid software package. The message is returned to the publisher as-is."""


def version_key(v):
    m = VERSION_RE.match(v or "")
    return (int(m.group(1)),) if m else (-1,)


def load_public_key(b64):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    try:
        raw = base64.b64decode((b64 or "").strip(), validate=True)
    except (binascii.Error, ValueError):
        raise ValueError("UPDATE_SOFTWARE_PUBKEY is not valid base64") from None
    if len(raw) != 32:
        raise ValueError("UPDATE_SOFTWARE_PUBKEY must be 32 bytes (raw ed25519 public key, base64)")
    return Ed25519PublicKey.from_public_bytes(raw)


def _verify(pub, mb, sig):
    from cryptography.exceptions import InvalidSignature
    try:
        pub.verify(base64.b64decode(sig.strip(), validate=True), mb)
    except (binascii.Error, ValueError, InvalidSignature):
        raise SoftwarePackageError("signature is not valid for the company's public key (UPDATE_SOFTWARE_PUBKEY)") from None


def inspect_software(path, pub=None) -> dict:
    """Validate the package zip. Returns {manifest, signature_verified}. Raises SoftwarePackageError."""
    try:
        zf = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as e:
        raise SoftwarePackageError(f"not a valid zip file: {e}") from None
    try:
        with zf:
            infos, seen, total = zf.infolist(), set(), 0
            if len(infos) > MAX_FILES + 2:
                raise SoftwarePackageError(f"package has more than {MAX_FILES} files")
            for info in infos:
                n = info.filename
                if n in seen:
                    raise SoftwarePackageError(f"duplicate entry in package: {n!r}")
                seen.add(n)
                if info.flag_bits & 0x1:
                    raise SoftwarePackageError(f"{n!r} is encrypted")
                if stat.S_ISLNK(info.external_attr >> 16):
                    raise SoftwarePackageError(f"{n!r} is a symlink")
                if n not in ("manifest.json", "signature") and not PATH_RE.match(n):
                    raise SoftwarePackageError(f"unexpected or unsafe entry in package: {n!r} (only manifest.json, signature, app/..., web/...)")
                total += info.file_size
                if total > MAX_TOTAL:
                    raise SoftwarePackageError(f"package is larger than {MAX_TOTAL >> 20} MB uncompressed")
            for n in ("manifest.json", "signature"):
                if n not in seen:
                    raise SoftwarePackageError(f"package has no {n} (packages must be signed with tools/build_detector_package.py)")
            mb = zf.read("manifest.json")
            sig = zf.read("signature")
            if len(mb) > MAX_MANIFEST or not 1 <= len(sig) <= MAX_SIGNATURE:
                raise SoftwarePackageError("manifest.json or signature has a bad size")
            if pub is not None:
                _verify(pub, mb, sig)
            try:
                m = json.loads(mb.decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as e:
                raise SoftwarePackageError(f"manifest.json is not valid JSON: {e}") from None
            if not isinstance(m, dict) or m.get("schema_version") != SCHEMA_VERSION or m.get("kind") != "detector":
                raise SoftwarePackageError("manifest: expected schema_version 1 and kind 'detector'")
            if not VERSION_RE.match(str(m.get("version") or "")):
                raise SoftwarePackageError("manifest: 'version' must be V<n> (V1, V2, ... V9999)")
            rb = m.get("requires_base")
            if not isinstance(rb, str) or not 1 <= len(rb) <= 128:
                raise SoftwarePackageError("manifest: 'requires_base' must be a string")
            if m.get("notes") is not None and (not isinstance(m["notes"], str) or len(m["notes"]) > 2000):
                raise SoftwarePackageError("manifest: 'notes' must be a string of at most 2000 characters")
            files = m.get("files")
            if not isinstance(files, dict) or not files or not all(isinstance(p, str) and PATH_RE.match(p) and isinstance(h, str)
                                                                    and SHA_RE.match(h) for p, h in files.items()):
                raise SoftwarePackageError("manifest: 'files' must map app/... and web/... paths to sha256")
            if set(files) != seen - {"manifest.json", "signature"}:
                raise SoftwarePackageError("package files do not match the manifest")
            for r in ("app/__init__.py", "app/server.py"):
                if r not in files:
                    raise SoftwarePackageError(f"package has no {r}")
            budget = MAX_TOTAL
            for n in sorted(files):
                h, size = hashlib.sha256(), 0
                with zf.open(n) as src:
                    for b in iter(lambda: src.read(1 << 20), b""):
                        size += len(b)
                        if size > budget:
                            raise SoftwarePackageError("package is larger than allowed uncompressed")
                        h.update(b)
                budget -= size
                if h.hexdigest() != files[n]:
                    raise SoftwarePackageError(f"sha256 of {n} does not match the manifest")
            iv = INIT_VERSION_RE.search(zf.read("app/__init__.py").decode("utf-8", "replace"))
            if not iv or iv.group(1) != m["version"]:
                raise SoftwarePackageError("app/__init__.py DETECTOR_VERSION does not match the manifest version")
    except (zipfile.BadZipFile, EOFError, OSError, RuntimeError) as e:
        raise SoftwarePackageError(f"corrupt zip: {e}") from None
    return {"manifest": m, "signature_verified": pub is not None}


def _write_json_atomic(path: Path, obj):
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class Conflict(Exception):
    pass


class SoftwareStore:
    def __init__(self, data):
        self.root = Path(data) / "software"
        self._lock = threading.Lock()

    def ensure(self):
        self.root.mkdir(parents=True, exist_ok=True)

    def list(self) -> list:
        """All published versions, newest first."""
        out = []
        try:
            dirs = [d for d in self.root.iterdir() if d.is_dir() and VERSION_RE.match(d.name)]
        except OSError:
            return out
        for d in dirs:
            r = self.get(d.name)
            if r:
                out.append(r)
        return sorted(out, key=lambda r: version_key(r["version"]), reverse=True)

    def get(self, version):
        if not VERSION_RE.match(version or ""):
            return None
        d = self.root / version
        try:
            r = json.loads((d / "release.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return r if isinstance(r, dict) and r.get("version") == version and (d / "package.zip").is_file() else None

    def package_path(self, version) -> Path:
        return self.root / version / "package.zip"

    def publish(self, upload: Path, info: dict, notes: str, customers: list, sha: str, size: int, published: str) -> dict:
        m = info["manifest"]
        v = m["version"]
        with self._lock:
            if self.get(v) is not None:
                raise Conflict(f"detector version {v} is already published (unpublish it first or bump the version)")
            self.ensure()
            rel = {"version": v, "requires_base": m["requires_base"], "created": m.get("created"),
                   "notes": notes or str(m.get("notes") or ""), "customers": customers, "published": published,
                   "package_sha256": sha, "package_bytes": size, "files": len(m["files"]),
                   "signature_verified": info["signature_verified"]}
            stage = self.root / f".tmp-{uuid.uuid4().hex[:12]}"
            stage.mkdir()
            try:
                os.replace(upload, stage / "package.zip")
                _write_json_atomic(stage / "release.json", rel)
                os.rename(stage, self.root / v)
                stage = None
            finally:
                if stage is not None:
                    shutil.rmtree(stage, ignore_errors=True)
            return rel

    def delete(self, version) -> bool:
        with self._lock:
            if self.get(version) is None:
                return False
            trash = self.root / f".del-{version}-{uuid.uuid4().hex[:8]}"
            os.rename(self.root / version, trash)
            shutil.rmtree(trash, ignore_errors=True)
            return True
