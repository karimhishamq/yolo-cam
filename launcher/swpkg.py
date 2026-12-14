"""Software packages of the detector and the trainer (schema_version 1): format, ed25519 verification, staging, and the
/data/software layout.

Shared by the launcher (re-verifies installed code before every start) and the apps (verify a download before installing
it), and by the company's tools/build_package.py (builds + signs). It lives in the launcher package because the launcher
is part of the image and never updated: every version running on an image uses the image's verification code, so a
package can never weaken the check that admits it.

Every function that depends on the module takes `module` (a launcher.modules.Module or "detector" / "trainer"; default
detector). A package is accepted only by its own kind: a trainer package never installs on a detector and vice versa.

Package = zip with exactly:
  manifest.json   {"schema_version":1, "kind":"detector"|"trainer", "version":"V<n>", "requires_base":"<base id>",
                   "created":"...Z", "notes":"...", "files":{"app/server.py":"<sha256>", ...}}   (every file, exact)
  signature       base64 ed25519 signature over the exact bytes of manifest.json (company private key)
  app/...         the module's Python package; detector: server.py + __init__.py with DETECTOR_VERSION == version;
                  trainer: main.py + __init__.py with TRAINER_VERSION == version
  web/...         the module's UI
Nothing else (no directories entries, no other top-level names, no symlinks, no absolute paths / '..', no duplicates, no
encryption); <= MAX_FILES files and MAX_TOTAL bytes uncompressed. Verification order: signature (before the manifest is
even parsed) -> manifest -> file set == manifest set -> every SHA-256 -> version in app/__init__.py -> requires_base.

Data layout (the module's own volume: detector /data, trainer /data):
  /data/software/state.json              written ONLY by the launcher: {current, previous, pending, last_failure, failures, history}
  /data/software/request.json            written by the app ("switch to <target>"), consumed (deleted) by the launcher
  /data/software/versions/<V<n>>/        {app/, web/, manifest.json, signature} - verified again before every start
  /data/software/versions/.tmp-*         staging (renamed into place = atomic install)
  /data/software/downloads/.tmp-*.zip    downloads in progress
"""
import base64
import binascii
import hashlib
import json
import os
import re
import shutil
import stat
import time
import uuid
import zipfile
from pathlib import Path

from .modules import DETECTOR, get as get_module

SCHEMA_VERSION = 1
KIND = DETECTOR.kind                 # default module (kept for callers written before the trainer had packages)
KINDS = ("detector", "trainer")
BUILTIN = "builtin"
MAX_TOTAL = 50 << 20
MAX_FILES = 5000
MAX_MANIFEST = 1 << 20
MAX_SIGNATURE = 1024
PATH_RE = re.compile(r"^(app|web)(/[A-Za-z0-9_][A-Za-z0-9._-]{0,99}){1,8}$")
# Software versions (detector and trainer alike) are named like the git branch they are built from: "V" + 1..9999 (V1,
# V2, ... V10), no leading zeros, uppercase V only. Ordered by the number. Nothing else is a version (no semver).
VERSION_RE = re.compile(r"^V([1-9][0-9]{0,3})\Z")       # \Z: no trailing newline; [0-9]: ASCII digits only
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
INIT_VERSION_RE = DETECTOR.init_version_re          # detector's; per module: get_module(m).init_version_re
TOP = {"app", "web", "manifest.json", "signature"}
REQUIRED = DETECTOR.required


class SoftwareError(Exception):
    """Invalid / unverifiable package or installed version. code: format|signature|hash|version|base|key|kind."""

    def __init__(self, msg, code="format"):
        super().__init__(msg)
        self.code = code


# ---------------- versions ----------------
def parse_version(v):
    """'V<n>' -> (n,); anything else (also legacy 'x.y.z' names, 'builtin', junk) -> None."""
    m = VERSION_RE.match(v) if isinstance(v, str) else None
    return (int(m.group(1)),) if m else None


def version_key(v):
    """Sort key (V2 > V1, V10 > V9); 'builtin' and junk sort first."""
    return parse_version(v) or (-1,)


def init_version(text, module=DETECTOR):
    """DETECTOR_VERSION / TRAINER_VERSION from the text of app/__init__.py (parsed, never executed)."""
    m = get_module(module).init_version_re.search(text or "")
    return m.group(1) if m else None


def builtin_version(builtin_dir, module=DETECTOR):
    try:
        return init_version((Path(builtin_dir) / "app" / "__init__.py").read_text(encoding="utf-8"), module)
    except OSError:
        return None


# ---------------- keys / signatures ----------------
def load_public_key(b64):
    """<PREFIX>_SOFTWARE_PUBKEY (DETECTOR_ / TRAINER_): base64 of the raw 32-byte ed25519 public key."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    try:
        raw = base64.b64decode((b64 or "").strip(), validate=True)
    except (binascii.Error, ValueError):
        raise SoftwareError("public key is not valid base64", "key") from None
    if len(raw) != 32:
        raise SoftwareError("public key must be 32 bytes (raw ed25519, base64)", "key")
    return Ed25519PublicKey.from_public_bytes(raw)


def public_key_b64(private_key) -> str:
    from cryptography.hazmat.primitives import serialization as ser
    return base64.b64encode(private_key.public_key().public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw)).decode()


def sign(private_key, data: bytes) -> str:
    return base64.b64encode(private_key.sign(data)).decode()


def verify_signature(pub, manifest_bytes: bytes, sig_bytes: bytes, module=DETECTOR) -> None:
    from cryptography.exceptions import InvalidSignature
    try:
        sig = base64.b64decode(sig_bytes.strip(), validate=True)
    except (binascii.Error, ValueError):
        raise SoftwareError("signature is not valid base64", "signature") from None
    try:
        pub.verify(sig, manifest_bytes)
    except (InvalidSignature, ValueError):
        raise SoftwareError(f"signature is not valid for this {get_module(module).kind}'s public key (not signed by the company, "
                            "or tampered)", "signature") from None


# ---------------- manifest ----------------
def manifest_bytes(m: dict) -> bytes:
    return json.dumps(m, indent=1, sort_keys=True, ensure_ascii=False).encode("utf-8")


def validate_manifest(m, module=DETECTOR) -> dict:
    mod = get_module(module)
    if not isinstance(m, dict):
        raise SoftwareError("manifest.json must contain a JSON object")
    if m.get("schema_version") != SCHEMA_VERSION:
        raise SoftwareError(f"manifest: unsupported schema_version {m.get('schema_version')!r} (expected {SCHEMA_VERSION})")
    if m.get("kind") != mod.kind:
        if m.get("kind") in KINDS:
            raise SoftwareError(f"this is a {m['kind']} package, not a {mod.kind} package", "kind")
        raise SoftwareError(f"manifest: 'kind' must be '{mod.kind}'")
    if parse_version(m.get("version")) is None:
        raise SoftwareError("manifest: 'version' must be V<n> (V1, V2, ... V9999)", "version")
    rb = m.get("requires_base")
    if not isinstance(rb, str) or not 1 <= len(rb) <= 128:
        raise SoftwareError("manifest: 'requires_base' must be a string")
    if m.get("notes") is not None and (not isinstance(m["notes"], str) or len(m["notes"]) > 2000):
        raise SoftwareError("manifest: 'notes' must be a string of at most 2000 characters")
    files = m.get("files")
    if not isinstance(files, dict) or not 1 <= len(files) <= MAX_FILES:
        raise SoftwareError(f"manifest: 'files' must map 1-{MAX_FILES} paths to sha256")
    for p, h in files.items():
        if not isinstance(p, str) or not PATH_RE.match(p):
            raise SoftwareError(f"manifest: bad file path {p!r}")
        if not isinstance(h, str) or not SHA_RE.match(h):
            raise SoftwareError(f"manifest: bad sha256 for {p!r}")
    for r in mod.required:
        if r not in files:
            raise SoftwareError(f"package has no {r}")
    return m


def _check_init(m, init_text, module=DETECTOR):
    mod = get_module(module)
    v = init_version(init_text, mod)
    if v != m["version"]:
        raise SoftwareError(f"app/__init__.py says {mod.version_const} {v!r}, the manifest says {m['version']!r}", "version")


def _check_base(m, base, module=DETECTOR):
    if base is not None and m["requires_base"] != base:
        kind = get_module(module).kind
        raise SoftwareError(f"version {m['version']} needs a new {kind} installation (built for base {m['requires_base']!r}, "
                            f"this {kind} is {base!r})", "base")


# ---------------- zip ----------------
def _member_names(zf):
    names, seen, total = [], set(), 0
    infos = zf.infolist()
    if len(infos) > MAX_FILES + 2:
        raise SoftwareError(f"package has more than {MAX_FILES} files")
    for info in infos:
        n = info.filename
        if n in seen:
            raise SoftwareError(f"duplicate entry in package: {n!r}")
        seen.add(n)
        if info.flag_bits & 0x1:
            raise SoftwareError(f"{n!r} is encrypted")
        if stat.S_ISLNK(info.external_attr >> 16):
            raise SoftwareError(f"{n!r} is a symlink")
        if n.endswith("/"):
            raise SoftwareError(f"directory entries are not allowed: {n!r}")
        if n not in ("manifest.json", "signature") and not PATH_RE.match(n):
            raise SoftwareError(f"unexpected or unsafe entry in package: {n!r} (only manifest.json, signature, app/..., web/...)")
        total += info.file_size
        if total > MAX_TOTAL:
            raise SoftwareError(f"package is larger than {MAX_TOTAL >> 20} MB uncompressed")
        names.append(n)
    for n in ("manifest.json", "signature"):
        if n not in seen:
            raise SoftwareError(f"package has no {n}")
    return names


def _read_capped(zf, name, cap):
    with zf.open(name) as f:
        data = f.read(cap + 1)
    if len(data) > cap:
        raise SoftwareError(f"{name!r} is too large")
    return data


def _hash_member(zf, name, budget, sink=None):
    h, n = hashlib.sha256(), 0
    with zf.open(name) as src:                         # streamed with a hard cap: zip headers can lie
        for b in iter(lambda: src.read(1 << 20), b""):
            n += len(b)
            if n > budget:
                raise SoftwareError("package is larger than allowed uncompressed")
            h.update(b)
            if sink is not None:
                sink.write(b)
    return h.hexdigest(), n


def inspect_zip(path, pub, base=None, extract_to=None, module=DETECTOR) -> dict:
    """Verify the package at `path` (signature, manifest, files, version, base). With extract_to, the files are written
    there while being hashed (the directory must exist and be empty). Returns the manifest."""
    try:
        zf = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as e:
        raise SoftwareError(f"not a valid zip file: {e}") from None
    try:
        with zf:
            names = _member_names(zf)
            mb = _read_capped(zf, "manifest.json", MAX_MANIFEST)
            sig = _read_capped(zf, "signature", MAX_SIGNATURE)
            verify_signature(pub, mb, sig, module)               # nothing of the manifest is trusted before this
            try:
                m = validate_manifest(json.loads(mb.decode("utf-8")), module)
            except (ValueError, UnicodeDecodeError) as e:
                raise SoftwareError(f"manifest.json is not valid JSON: {e}") from None
            files = set(names) - {"manifest.json", "signature"}
            if files != set(m["files"]):
                extra, missing = sorted(files - set(m["files"]))[:3], sorted(set(m["files"]) - files)[:3]
                raise SoftwareError(f"package files do not match the manifest (extra {extra}, missing {missing})", "hash")
            budget = MAX_TOTAL
            for n in sorted(files):
                sink = None
                if extract_to is not None:
                    dest = Path(extract_to) / n
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    sink = open(dest, "xb")
                try:
                    digest, size = _hash_member(zf, n, budget, sink)
                finally:
                    if sink is not None:
                        sink.close()
                budget -= size
                if digest != m["files"][n]:
                    raise SoftwareError(f"sha256 of {n} does not match the manifest (corrupt or tampered)", "hash")
            _check_init(m, zf.read("app/__init__.py").decode("utf-8", "replace"), module)
            if extract_to is not None:
                (Path(extract_to) / "manifest.json").write_bytes(mb)
                (Path(extract_to) / "signature").write_bytes(sig)
    except (zipfile.BadZipFile, EOFError, OSError, RuntimeError) as e:
        raise SoftwareError(f"corrupt zip: {e}") from None
    _check_base(m, base, module)
    return m


# ---------------- installed versions ----------------
def verify_dir(vdir, pub, base=None, expect_version=None, module=DETECTOR) -> dict:
    """Re-verify an installed version directory: signature, exact file set (no extras, no symlinks, no __pycache__),
    every SHA-256, version == directory name (or expect_version for a staging dir), base. Returns the manifest; raises
    SoftwareError."""
    vdir = Path(vdir)
    expect = expect_version or vdir.name
    try:
        top = {p.name for p in vdir.iterdir()}
    except OSError as e:
        raise SoftwareError(f"version directory unreadable: {e}") from None
    if top != TOP:
        raise SoftwareError(f"unexpected content in {vdir.name}: {sorted(top ^ TOP)}", "hash")
    try:
        mb = (vdir / "manifest.json").read_bytes()
        sig = (vdir / "signature").read_bytes()
    except OSError as e:
        raise SoftwareError(f"cannot read manifest/signature: {e}") from None
    if len(mb) > MAX_MANIFEST or len(sig) > MAX_SIGNATURE:
        raise SoftwareError("manifest or signature too large")
    verify_signature(pub, mb, sig, module)
    try:
        m = validate_manifest(json.loads(mb.decode("utf-8")), module)
    except (ValueError, UnicodeDecodeError) as e:
        raise SoftwareError(f"manifest.json is not valid JSON: {e}") from None
    if m["version"] != expect:
        raise SoftwareError(f"directory {vdir.name} holds version {m['version']} (expected {expect})", "version")
    found = {}
    for sub in ("app", "web"):
        root = vdir / sub
        if root.is_symlink() or not root.is_dir():
            raise SoftwareError(f"{sub}/ is missing or not a directory", "hash")
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            for d in dirnames:
                if os.path.islink(os.path.join(dirpath, d)):
                    raise SoftwareError(f"symlink in installed version: {d}", "hash")
            for f in filenames:
                full = os.path.join(dirpath, f)
                rel = os.path.relpath(full, vdir).replace(os.sep, "/")
                st = os.lstat(full)
                if not stat.S_ISREG(st.st_mode):
                    raise SoftwareError(f"not a regular file: {rel}", "hash")
                found[rel] = full
    if set(found) != set(m["files"]):
        extra, missing = sorted(set(found) - set(m["files"]))[:3], sorted(set(m["files"]) - set(found))[:3]
        raise SoftwareError(f"installed files do not match the manifest (extra {extra}, missing {missing})", "hash")
    for rel, full in found.items():
        h = hashlib.sha256()
        with open(full, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        if h.hexdigest() != m["files"][rel]:
            raise SoftwareError(f"{rel} was modified after installation", "hash")
    _check_init(m, (vdir / "app" / "__init__.py").read_text(encoding="utf-8", errors="replace"), module)
    _check_base(m, base, module)
    return m


def read_manifest_unverified(vdir):
    """For listings only (never for running code)."""
    try:
        m = json.loads((Path(vdir) / "manifest.json").read_text(encoding="utf-8"))
        return m if isinstance(m, dict) else None
    except (OSError, ValueError):
        return None


# ---------------- layout + state ----------------
def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z"


def write_json_atomic(path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def default_state() -> dict:
    return {"current": BUILTIN, "previous": None, "pending": None, "pending_since": None, "builtin_version": None,
            "last_failure": None, "failures": [], "history": []}


def valid_target(v) -> bool:
    return v == BUILTIN or parse_version(v) is not None


def normalize_state(raw) -> dict:
    s = default_state()
    if isinstance(raw, dict):
        for k in s:
            if k in raw:
                s[k] = raw[k]
    if not valid_target(s["current"]):
        s["current"] = BUILTIN
    for k in ("previous", "pending"):
        if s[k] is not None and not valid_target(s[k]):
            s[k] = None
    for k in ("failures", "history"):
        if not isinstance(s[k], list):
            s[k] = []
    if s["last_failure"] is not None and not isinstance(s["last_failure"], dict):
        s["last_failure"] = None
    return s


class Layout:
    def __init__(self, data, module=DETECTOR):
        self.module = get_module(module)
        self.root = Path(data) / "software"
        self.versions = self.root / "versions"
        self.downloads = self.root / "downloads"
        self.state_path = self.root / "state.json"
        self.request_path = self.root / "request.json"

    def ensure(self):
        for d in (self.versions, self.downloads):
            d.mkdir(parents=True, exist_ok=True)

    def vdir(self, version) -> Path:
        if parse_version(version) is None:
            raise SoftwareError(f"bad version {version!r}", "version")
        return self.versions / version

    def read_state(self) -> dict:
        return normalize_state(read_json(self.state_path))

    def write_state(self, s) -> None:          # launcher only
        write_json_atomic(self.state_path, s)

    def installed(self) -> list:
        """Installed version names (directory names), newest first. Not verified. Directories that are not V<n> names
        (e.g. legacy x.y.z ones) are ignored: never listed, run or pruned."""
        try:
            out = [d.name for d in self.versions.iterdir() if d.is_dir() and parse_version(d.name)]
        except OSError:
            return []
        return sorted(out, key=version_key, reverse=True)

    # ---- switch request (app -> launcher) ----
    def write_request(self, target, rid=None) -> dict:
        if not valid_target(target):
            raise SoftwareError(f"bad target {target!r}", "version")
        req = {"target": target, "id": rid or uuid.uuid4().hex[:12], "requested": now_iso()}
        write_json_atomic(self.request_path, req)
        return req

    def read_request(self):
        r = read_json(self.request_path)
        return r if isinstance(r, dict) and valid_target(r.get("target")) else None

    def take_request(self):
        """Launcher: read and delete the request (a malformed one is deleted too)."""
        if not self.request_path.exists():
            return None
        r = self.read_request()
        try:
            self.request_path.unlink()
        except OSError:
            pass
        return r

    # ---- install ----
    def install_zip(self, zip_path, pub, base) -> dict:
        """Verify + extract into versions/.tmp-*, verify the extracted tree again, rename into place. An existing directory
        of the same version (e.g. a damaged one) is replaced. Returns the manifest."""
        self.ensure()
        stage = self.versions / f".tmp-{uuid.uuid4().hex[:12]}"
        stage.mkdir()
        try:
            m = inspect_zip(zip_path, pub, base, extract_to=stage, module=self.module)
            verify_dir(stage, pub, base, expect_version=m["version"], module=self.module)
            dest = self.versions / m["version"]
            if dest.exists():
                trash = self.versions / f".del-{m['version']}-{uuid.uuid4().hex[:8]}"
                os.rename(dest, trash)
                shutil.rmtree(trash, ignore_errors=True)
            os.rename(stage, dest)
            stage = None
            return m
        finally:
            if stage is not None:
                shutil.rmtree(stage, ignore_errors=True)

    def remove(self, version) -> None:
        d = self.vdir(version)
        if d.exists():
            trash = self.versions / f".del-{version}-{uuid.uuid4().hex[:8]}"
            os.rename(d, trash)
            shutil.rmtree(trash, ignore_errors=True)

    def cleanup(self) -> None:
        """Leftovers of interrupted installs/downloads."""
        for d, pat in ((self.versions, ".tmp-*"), (self.versions, ".del-*"), (self.downloads, ".tmp-*")):
            try:
                for p in d.glob(pat):
                    shutil.rmtree(p, ignore_errors=True) if p.is_dir() else p.unlink()
            except OSError:
                pass
