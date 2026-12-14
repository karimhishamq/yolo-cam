"""Base id (<PREFIX>_BASE: DETECTOR_BASE / TRAINER_BASE): the id of everything in a module's image that a software package
does NOT carry (Python, system packages, Python libraries, the launcher itself).

A software package (app/ + web/ only) declares the base it was built against (`requires_base`); a detector / trainer
installs and runs it only if that equals its own image's base. The id is DERIVED, never typed by hand, so it cannot be
forgotten:

    detector: py<python>-ort<onnxruntime>-ul<ultralytics>-<10 hex of sha256 over Dockerfile, requirements.txt,
                                                            requirements-teach.txt, launcher/*.py and LAUNCHER_API>
    trainer:  py<python>-ul<ultralytics>-<10 hex of sha256 over Dockerfile, launcher/*.py and LAUNCHER_API>
              (the trainer pins its libraries inline in its Dockerfile)

e.g. "py3.11.15-ort1.20.1-ul8.4.226-3f2a9c01be". Line endings are normalised (CRLF == LF) so a Windows checkout and a
Linux build give the same id. The image computes it at build time (the Dockerfile writes /app/launcher/BASE); the package
builder (tools/build_package.py) computes it from the same files of the working tree. Changing any of those files
therefore means "new installation needed" for packages built afterwards, which is exactly the rule: library, system or
launcher changes need a new image. The kind is hashed too, so a detector and a trainer never share a base id.

Override for local runs / tests: env <PREFIX>_BASE.

    python -m launcher.base [--module detector|trainer] <module_dir> [launcher_dir]     (used by the Dockerfiles)
"""
import hashlib
import os
import re
import sys
from pathlib import Path

from . import LAUNCHER_API
from .modules import DETECTOR, get

LAUNCHER_DIR = Path(__file__).resolve().parent
BASE_FILE = LAUNCHER_DIR / "BASE"
BASE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,127}$")


def _pin(text, name):
    m = re.search(rf"""(?:^|[\s"'])\s*{re.escape(name)}==([^\s;#"'\\]+)""", text, re.M | re.I)
    return m.group(1) if m else "x"


def compute_base(src_dir, launcher_dir=None, module=DETECTOR) -> str:
    """Base id from the module's base_inputs in <src_dir> and <launcher_dir>/*.py (default: <src_dir>/launcher if it
    exists - the image layout /app/launcher - else this launcher package)."""
    mod = get(module)
    src = Path(src_dir)
    if launcher_dir:
        ldir = Path(launcher_dir)
    else:
        ldir = src / "launcher" if (src / "launcher" / "__init__.py").is_file() else LAUNCHER_DIR
    h = hashlib.sha256(f"launcher-api:{LAUNCHER_API}\0".encode())
    if mod is not DETECTOR:
        h.update(f"kind:{mod.kind}\0".encode())
    texts = {}
    for name in mod.base_inputs:
        data = (src / name).read_bytes().replace(b"\r\n", b"\n")
        texts[name] = data.decode("utf-8", "replace")
        h.update(name.encode() + b"\0" + data + b"\0")
    for p in sorted(ldir.glob("*.py")):
        h.update(b"launcher/" + p.name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    m = re.search(r"^FROM\s+python:(\d+\.\d+(?:\.\d+)?)\S*\s+AS\s+base\s*$", texts.get("Dockerfile", ""), re.M | re.I)
    parts = [f"py{m.group(1) if m else 'x'}"] + [f"{label}{_pin(texts.get(f, ''), pkg)}" for label, pkg, f in mod.base_pins]
    return "-".join(parts + [h.hexdigest()[:10]])


def image_base(module=DETECTOR):
    """This image's base id: env <PREFIX>_BASE, else the BASE file written at image build time, else None."""
    v = (os.environ.get(f"{get(module).prefix}_BASE") or "").strip()
    if not v:
        try:
            v = BASE_FILE.read_text(encoding="utf-8").strip()
        except OSError:
            return None
    return v if BASE_RE.match(v) else None


def main(argv):
    args = list(argv)
    module = DETECTOR
    if len(args) >= 2 and args[0] == "--module":
        module, args = get(args[1]), args[2:]
    print(compute_base(args[0] if args else LAUNCHER_DIR.parent, args[1] if len(args) > 1 else None, module))


if __name__ == "__main__":
    main(sys.argv[1:])
