"""Helpers for detector software package tests: keys, minimal code trees and signed packages (built like
tools/build_detector_package.py, but with a chosen version / base)."""
import base64
import hashlib
import zipfile

from cryptography.hazmat.primitives import serialization as ser
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from launcher import swpkg

BASE = "py3.11-test-base1"


def keypair():
    k = Ed25519PrivateKey.generate()
    return k, base64.b64encode(k.public_key().public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw)).decode()


def tree(version, server="app = None\n"):
    """{path: bytes} of a minimal detector code tree."""
    return {"app/__init__.py": f'"""test"""\nDETECTOR_VERSION = "{version}"\n'.encode(),
            "app/server.py": server.encode(),
            "web/index.html": f"<html>{version}</html>".encode()}


def manifest(files, version, base=BASE, notes=""):
    return {"schema_version": 1, "kind": "detector", "version": version, "requires_base": base, "created": "2026-12-14T10:00:00Z",
            "notes": notes, "files": {p: hashlib.sha256(d).hexdigest() for p, d in files.items()}}


def make_pkg(path, key, version="1.3.0", base=BASE, files=None, man=None, extra=None, skip=(), sig=None, notes=""):
    """Signed package zip. files: override the tree; man: override the manifest dict (signed as given);
    extra: {name: bytes} additional zip members (not in the manifest); skip: members to leave out; sig: raw signature bytes."""
    files = files if files is not None else tree(version)
    m = man if man is not None else manifest(files, version, base, notes)
    mb = swpkg.manifest_bytes(m)
    s = sig if sig is not None else swpkg.sign(key, mb).encode()
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in [("manifest.json", mb), ("signature", s)] + list(files.items()) + list((extra or {}).items()):
            if name not in skip:
                z.writestr(name, data)
    return path
