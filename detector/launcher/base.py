"""DETECTOR_BASE: the id of everything in the detector image that a software package does NOT carry (Python, system
packages, Python libraries, the launcher itself).

A software package (app/ + web/ only) declares the base it was built against (`requires_base`); a detector installs and
runs it only if that equals its own image's base. The id is DERIVED, never typed by hand, so it cannot be forgotten:

    py<python>-ort<onnxruntime>-ul<ultralytics>-<10 hex of sha256 over Dockerfile, requirements.txt,
                                                  requirements-teach.txt, launcher/*.py and LAUNCHER_API>

e.g. "py3.11.15-ort1.20.1-ul8.4.226-3f2a9c01be". Line endings are normalised (CRLF == LF) so a Windows checkout and a
Linux build give the same id. The image computes it at build time (Dockerfile writes /app/launcher/BASE); the package
builder (tools/build_detector_package.py) computes it from the same files of the working tree. Changing any of those files
therefore means "new detector installation needed" for packages built afterwards, which is exactly the rule: library,
system or launcher changes need a new image.

Override for local runs / tests: env DETECTOR_BASE.
"""
import hashlib
import os
import re
import sys
from pathlib import Path

from . import LAUNCHER_API

BASE_FILE = Path(__file__).resolve().parent / "BASE"
BASE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]{0,127}$")
INPUTS = ("Dockerfile", "requirements.txt", "requirements-teach.txt")


def _pin(text, name):
    m = re.search(rf"^\s*{re.escape(name)}==([^\s;#]+)", text, re.M | re.I)
    return m.group(1) if m else "x"


def compute_base(src_dir, launcher_dir=None) -> str:
    """Base id from <src_dir>/{Dockerfile, requirements.txt, requirements-teach.txt} and <launcher_dir>/*.py
    (default <src_dir>/launcher)."""
    src = Path(src_dir)
    ldir = Path(launcher_dir) if launcher_dir else src / "launcher"
    h = hashlib.sha256(f"launcher-api:{LAUNCHER_API}\0".encode())
    texts = {}
    for name in INPUTS:
        data = (src / name).read_bytes().replace(b"\r\n", b"\n")
        texts[name] = data.decode("utf-8", "replace")
        h.update(name.encode() + b"\0" + data + b"\0")
    for p in sorted(ldir.glob("*.py")):
        h.update(b"launcher/" + p.name.encode() + b"\0" + p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    m = re.search(r"^FROM\s+python:(\d+\.\d+(?:\.\d+)?)\S*\s+AS\s+base\s*$", texts["Dockerfile"], re.M | re.I)
    py = m.group(1) if m else "x"
    return f"py{py}-ort{_pin(texts['requirements.txt'], 'onnxruntime')}-ul{_pin(texts['requirements-teach.txt'], 'ultralytics')}-{h.hexdigest()[:10]}"


def image_base():
    """This image's base id: env DETECTOR_BASE, else the BASE file written at image build time, else None."""
    v = (os.environ.get("DETECTOR_BASE") or "").strip()
    if not v:
        try:
            v = BASE_FILE.read_text(encoding="utf-8").strip()
        except OSError:
            return None
    return v if BASE_RE.match(v) else None


if __name__ == "__main__":     # python -m launcher.base <src_dir> [launcher_dir]   (used by the Dockerfile)
    print(compute_base(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent,
                       sys.argv[2] if len(sys.argv) > 2 else None))
