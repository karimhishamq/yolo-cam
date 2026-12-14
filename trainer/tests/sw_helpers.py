"""Helpers for trainer software package tests: keys, minimal trainer code trees and signed packages (built like
tools/build_package.py --module trainer, but with a chosen version / base / kind)."""
import base64
import hashlib
import zipfile

from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from launcher import swpkg

BASE = "py3.11-trainer-test-base1"


def keypair():
    k = Ed25519PrivateKey.generate()
    return k, base64.b64encode(k.public_key().public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw)).decode()


def tree(version, kind="trainer"):
    """{path: bytes} of a minimal trainer (or detector) code tree."""
    if kind == "detector":
        return {"app/__init__.py": f'DETECTOR_VERSION = "{version}"\n'.encode(), "app/server.py": b"app = None\n",
                "web/index.html": f"<html>{version}</html>".encode()}
    return {"app/__init__.py": f'"""test"""\nTRAINER_VERSION = "{version}"\n'.encode(), "app/main.py": b"app = None\n",
            "web/index.html": f"<html>{version}</html>".encode()}


def manifest(files, version, base=BASE, notes="", kind="trainer"):
    return {"schema_version": 1, "kind": kind, "version": version, "requires_base": base, "created": "2026-12-14T10:00:00Z",
            "notes": notes, "files": {p: hashlib.sha256(d).hexdigest() for p, d in files.items()}}


def make_pkg(path, key, version="V3", base=BASE, files=None, man=None, kind="trainer", notes=""):
    files = files if files is not None else tree(version, kind)
    m = man if man is not None else manifest(files, version, base, notes, kind)
    mb = swpkg.manifest_bytes(m)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in [("manifest.json", mb), ("signature", swpkg.sign(key, mb).encode())] + list(files.items()):
            z.writestr(name, data)
    return path
