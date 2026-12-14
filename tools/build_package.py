"""Build + sign a software package of the detector or the trainer from the working tree (company tool).

    python tools/build_package.py --module detector|trainer --key ~/.yolo-cam/signing.key [--notes "Fixes ..."] [--out dist/]
                                  [--src detector/|trainer/] [--allow-branch-mismatch]

Packs <module>/app and <module>/web (no __pycache__/.pyc; nothing else), version = DETECTOR_VERSION / TRAINER_VERSION from
<module>/app/__init__.py, kind = the module, requires_base = the module's base id computed from its Dockerfile
(+ requirements*.txt for the detector) and the shared launcher/ package (launcher/base.py; the image computes the same id
at build time). Signs manifest.json with the private key (env SIGNING_KEY_PASSPHRASE if the key is encrypted), writes
dist/yolo-cam-<module>-<version>.zip deterministically and verifies the result with the matching public key before
printing it. Publish it with tools/publish_package.py (or tools/publish_detector.py).

Version names: a version is named like the git branch it is released from, "V" + 1..9999 (V1, V2, V3 ...). A release
of branch V<n> is detector V<n> AND trainer V<n>, built and published separately (one run per module). The version
constant must be such a name. When the tree is in a git work tree, the current branch is checked: on a V<n> branch with
ANOTHER name than the version constant the build is refused (--allow-branch-mismatch overrides); on any other branch
(main, a feature branch, detached HEAD, no git) a warning is printed and the build goes on.

Library / system / launcher changes are NOT shipped by a package: they change the base id, and installations with the old
image list such a package as "needs a new detector/trainer installation".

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
CONSTS = {"detector": "DETECTOR_VERSION", "trainer": "TRAINER_VERSION"}


def git_branch(src_dir):
    """Current branch of the git work tree holding `src_dir`; None without git, outside a work tree or detached."""
    try:
        r = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(src_dir), capture_output=True, text=True,
                           timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    name = r.stdout.strip() if r.returncode == 0 else ""
    return name if name and name != "HEAD" else None


def branch_check(version, branch, const="DETECTOR_VERSION"):
    """("ok"|"warn"|"error", message|None) for building `version` on git branch `branch` (None = unknown). Pure."""
    if branch is None:
        return "warn", (f"warning: cannot tell the git branch (no git work tree or detached HEAD); building version {version} - "
                        f"releases should be built on the branch named {version}")
    if BRANCH_VERSION_RE.match(branch):
        if branch != version:
            return "error", (f"refusing to build: the git branch is {branch} but {const} in app/__init__.py is {version}. "
                             f"A version is named like its branch: set {const} = \"{branch}\" (or check out "
                             f"branch {version}); --allow-branch-mismatch builds anyway")
        return "ok", None
    return "warn", (f"warning: the git branch {branch!r} is not a version branch (V1, V2, ...); building version {version} - "
                    f"releases should be built on the branch named {version}")


def launcher_dir_for(src_dir) -> Path:
    """The launcher package that goes into this module's image: <src>/launcher (image layout), else <src>/../launcher
    (the shared package at the repository root), else this repository's launcher/."""
    src = Path(src_dir)
    for d in (src / "launcher", src.parent / "launcher", REPO / "launcher"):
        if (d / "swpkg.py").is_file():
            return d.resolve()
    sys.exit(f"cannot find the launcher package for {src} (expected {src.parent / 'launcher'})")


def import_launcher(src_dir):
    ldir = launcher_dir_for(src_dir)
    if str(ldir.parent) not in sys.path:
        sys.path.insert(0, str(ldir.parent))
    from launcher import swpkg
    from launcher.base import compute_base
    from launcher.modules import get
    return swpkg, compute_base, get, ldir


def load_private_key(path):
    from cryptography.hazmat.primitives import serialization as ser
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    pw = os.environ.get("SIGNING_KEY_PASSPHRASE")
    key = ser.load_pem_private_key(Path(path).expanduser().read_bytes(), password=pw.encode() if pw else None)
    if not isinstance(key, Ed25519PrivateKey):
        sys.exit("the key file is not an ed25519 private key")
    return key


def collect(src_dir, swpkg):
    files = {}
    for sub in ("app", "web"):
        root = src_dir / sub
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
            for f in sorted(filenames):
                if f.endswith((".pyc", ".pyo")):
                    continue
                full = Path(dirpath) / f
                rel = full.relative_to(src_dir).as_posix()
                if full.is_symlink() or not swpkg.PATH_RE.match(rel):
                    sys.exit(f"cannot package {rel}: symlink or name not allowed in a package ({swpkg.PATH_RE.pattern})")
                files[rel] = full
    return dict(sorted(files.items()))


def build(src_dir, key, out_dir, notes="", module="detector"):
    src_dir = Path(src_dir)
    swpkg, compute_base, get_module, ldir = import_launcher(src_dir)
    mod = get_module(module)
    files = collect(src_dir, swpkg)
    version = swpkg.init_version((src_dir / "app" / "__init__.py").read_text(encoding="utf-8"), mod)
    if swpkg.parse_version(version) is None:
        sys.exit(f"{mod.version_const} in app/__init__.py must be a version name V<n> like the branch, e.g. \"V2\" (got {version!r})")
    base = compute_base(src_dir, ldir, mod)
    manifest = {"schema_version": swpkg.SCHEMA_VERSION, "kind": mod.kind, "version": version, "requires_base": base,
                "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "notes": notes,
                "files": {rel: hashlib.sha256(p.read_bytes()).hexdigest() for rel, p in files.items()}}
    swpkg.validate_manifest(manifest, mod)
    mb = swpkg.manifest_bytes(manifest)
    sig = swpkg.sign(key, mb).encode()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"yolo-cam-{mod.kind}-{version}.zip"
    tmp = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in [("manifest.json", mb), ("signature", sig)] + [(rel, p.read_bytes()) for rel, p in files.items()]:
            zi = zipfile.ZipInfo(name, FIXED_TIME)
            zi.compress_type, zi.external_attr = zipfile.ZIP_DEFLATED, 0o644 << 16
            z.writestr(zi, data)
    pub = swpkg.load_public_key(swpkg.public_key_b64(key))
    swpkg.inspect_zip(tmp, pub, base, module=mod)       # self-check: exactly what a detector / trainer will verify
    os.replace(tmp, out)
    return out, manifest, swpkg.public_key_b64(key)


def parser(module=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    if module is None:
        ap.add_argument("--module", required=True, choices=sorted(CONSTS), help="which module to package")
    ap.add_argument("--key", required=True, help="private signing key (PEM) from tools/gen_signing_key.py")
    ap.add_argument("--notes", default="", help="release notes shown in the System updates tab (max 2000 characters)")
    ap.add_argument("--out", default=str(REPO / "dist"), help="output directory (default dist/)")
    ap.add_argument("--src", default=None, help="module source tree (default <repo>/<module>/)")
    ap.add_argument("--allow-branch-mismatch", action="store_true",
                    help="build even if the git branch is a V<n> name other than the version constant")
    return ap


def run(a, module):
    src = Path(a.src or (REPO / module)).resolve()
    swpkg, _, get_module, _ = import_launcher(src)
    mod = get_module(module)
    version = swpkg.builtin_version(src, mod)
    if swpkg.parse_version(version) is None:
        sys.exit(f"{mod.version_const} in app/__init__.py must be a version name V<n> like the branch, e.g. \"V2\" (got {version!r})")
    level, msg = branch_check(version, git_branch(src), mod.version_const)
    if level == "error":
        if not a.allow_branch_mismatch:
            sys.exit(msg)
        print(f"warning: --allow-branch-mismatch, building anyway. {msg}", file=sys.stderr)
    elif level == "warn":
        print(msg, file=sys.stderr)
    try:
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "app", "web"], cwd=src, capture_output=True, text=True).stdout.strip()
        if dirty:
            print(f"warning: {module}/app or {module}/web has uncommitted changes - the package contains them", file=sys.stderr)
    except OSError:
        pass
    out, m, pub = build(src, load_private_key(a.key), Path(a.out), a.notes, mod)
    data = out.read_bytes()
    print(f"package:       {out}")
    print(f"kind:          {m['kind']}")
    print(f"version:       {m['version']}")
    print(f"requires_base: {m['requires_base']}")
    print(f"files:         {len(m['files'])}")
    print(f"bytes:         {len(data)}")
    print(f"sha256:        {hashlib.sha256(data).hexdigest()}")
    print(f"public key:    {pub}  (must equal {mod.prefix}_SOFTWARE_PUBKEY of every {mod.kind})")
    return 0


def main(argv=None):
    a = parser().parse_args(argv)
    return run(a, a.module)


if __name__ == "__main__":
    sys.exit(main())
