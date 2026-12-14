"""Build + sign a detector software package from the working tree (company tool).

    python tools/build_detector_package.py --key ~/.yolo-cam/detector-signing.key [--notes "Fixes ..."] [--out dist/]
                                           [--detector detector/] [--allow-branch-mismatch]

Packs detector/app and detector/web (no __pycache__/.pyc; nothing else), version = DETECTOR_VERSION from
detector/app/__init__.py, requires_base = the base id computed from detector/{Dockerfile, requirements*.txt, launcher/}
(launcher/base.py; the image computes the same id at build time). Signs manifest.json with the private key (env
SIGNING_KEY_PASSPHRASE if the key is encrypted), writes dist/yolo-cam-detector-<version>.zip deterministically and
verifies the result with the matching public key before printing it. Publish it with tools/publish_detector.py.

Version names: a detector version is named like the git branch it is released from, "V" + 1..9999 (V1, V2, V3 ...).
DETECTOR_VERSION must be such a name. When the detector tree is in a git work tree, the current branch is checked: on a
V<n> branch with ANOTHER name than DETECTOR_VERSION the build is refused (--allow-branch-mismatch overrides); on any other
branch (main, a feature branch, detached HEAD, no git) a warning is printed and the build goes on.

Library / system / launcher changes are NOT shipped by a package: they change the base id, and detectors with the old
image list such a package as "needs a new detector installation".

Needs `cryptography` (pip install cryptography==44.0.0).
"""
import argparse
import hashlib
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
FIXED_TIME = (1980, 1, 1, 0, 0, 0)
BRANCH_VERSION_RE = re.compile(r"^V([1-9][0-9]{0,3})\Z")       # same rule as launcher/swpkg.py VERSION_RE


def git_branch(detector_dir):
    """Current branch of the git work tree holding `detector_dir`; None without git, outside a work tree or detached."""
    try:
        r = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(detector_dir), capture_output=True, text=True,
                           timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    name = r.stdout.strip() if r.returncode == 0 else ""
    return name if name and name != "HEAD" else None


def branch_check(version, branch):
    """("ok"|"warn"|"error", message|None) for building `version` on git branch `branch` (None = unknown). Pure."""
    if branch is None:
        return "warn", (f"warning: cannot tell the git branch (no git work tree or detached HEAD); building version {version} - "
                        f"releases should be built on the branch named {version}")
    if BRANCH_VERSION_RE.match(branch):
        if branch != version:
            return "error", (f"refusing to build: the git branch is {branch} but DETECTOR_VERSION in app/__init__.py is {version}. "
                             f"A detector version is named like its branch: set DETECTOR_VERSION = \"{branch}\" (or check out "
                             f"branch {version}); --allow-branch-mismatch builds anyway")
        return "ok", None
    return "warn", (f"warning: the git branch {branch!r} is not a version branch (V1, V2, ...); building version {version} - "
                    f"releases should be built on the branch named {version}")


def load_private_key(path):
    from cryptography.hazmat.primitives import serialization as ser
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    pw = os.environ.get("SIGNING_KEY_PASSPHRASE")
    key = ser.load_pem_private_key(Path(path).expanduser().read_bytes(), password=pw.encode() if pw else None)
    if not isinstance(key, Ed25519PrivateKey):
        sys.exit("the key file is not an ed25519 private key")
    return key


def collect(detector_dir, swpkg):
    files = {}
    for sub in ("app", "web"):
        root = detector_dir / sub
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
            for f in sorted(filenames):
                if f.endswith((".pyc", ".pyo")):
                    continue
                full = Path(dirpath) / f
                rel = full.relative_to(detector_dir).as_posix()
                if full.is_symlink() or not swpkg.PATH_RE.match(rel):
                    sys.exit(f"cannot package {rel}: symlink or name not allowed in a package ({swpkg.PATH_RE.pattern})")
                files[rel] = full
    return dict(sorted(files.items()))


def build(detector_dir, key, out_dir, notes=""):
    sys.path.insert(0, str(detector_dir))
    from launcher import swpkg
    from launcher.base import compute_base
    files = collect(detector_dir, swpkg)
    version = swpkg.init_version((detector_dir / "app" / "__init__.py").read_text(encoding="utf-8"))
    if swpkg.parse_version(version) is None:
        sys.exit(f"DETECTOR_VERSION in app/__init__.py must be a version name V<n> like the branch, e.g. \"V2\" (got {version!r})")
    base = compute_base(detector_dir)
    manifest = {"schema_version": swpkg.SCHEMA_VERSION, "kind": swpkg.KIND, "version": version, "requires_base": base,
                "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "notes": notes,
                "files": {rel: hashlib.sha256(p.read_bytes()).hexdigest() for rel, p in files.items()}}
    swpkg.validate_manifest(manifest)
    mb = swpkg.manifest_bytes(manifest)
    sig = swpkg.sign(key, mb).encode()
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"yolo-cam-detector-{version}.zip"
    tmp = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in [("manifest.json", mb), ("signature", sig)] + [(rel, p.read_bytes()) for rel, p in files.items()]:
            zi = zipfile.ZipInfo(name, FIXED_TIME)
            zi.compress_type, zi.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(zi, data)
    pub = swpkg.load_public_key(swpkg.public_key_b64(key))
    swpkg.inspect_zip(tmp, pub, base)                   # self-check: exactly what a detector will verify
    os.replace(tmp, out)
    return out, manifest, swpkg.public_key_b64(key)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--key", required=True, help="private signing key (PEM) from tools/gen_signing_key.py")
    ap.add_argument("--notes", default="", help="release notes shown to customers (max 2000 characters)")
    ap.add_argument("--out", default=str(REPO / "dist"), help="output directory (default dist/)")
    ap.add_argument("--detector", default=str(REPO / "detector"), help="detector source tree (default detector/)")
    ap.add_argument("--allow-branch-mismatch", action="store_true",
                    help="build even if the git branch is a V<n> name other than DETECTOR_VERSION")
    a = ap.parse_args(argv)
    det = Path(a.detector).resolve()
    sys.path.insert(0, str(det))
    from launcher import swpkg
    version = swpkg.builtin_version(det)
    if swpkg.parse_version(version) is None:
        sys.exit(f"DETECTOR_VERSION in app/__init__.py must be a version name V<n> like the branch, e.g. \"V2\" (got {version!r})")
    level, msg = branch_check(version, git_branch(det))
    if level == "error":
        if not a.allow_branch_mismatch:
            sys.exit(msg)
        print(f"warning: --allow-branch-mismatch, building anyway. {msg}", file=sys.stderr)
    elif level == "warn":
        print(msg, file=sys.stderr)
    try:
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "app", "web"], cwd=det, capture_output=True, text=True).stdout.strip()
        if dirty:
            print("warning: detector/app or detector/web has uncommitted changes - the package contains them", file=sys.stderr)
    except OSError:
        pass
    out, m, pub = build(det, load_private_key(a.key), Path(a.out), a.notes)
    data = out.read_bytes()
    print(f"package:       {out}")
    print(f"version:       {m['version']}")
    print(f"requires_base: {m['requires_base']}")
    print(f"files:         {len(m['files'])}")
    print(f"bytes:         {len(data)}")
    print(f"sha256:        {hashlib.sha256(data).hexdigest()}")
    print(f"public key:    {pub}  (must equal the detectors' DETECTOR_SOFTWARE_PUBKEY)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
