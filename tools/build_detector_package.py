"""Build + sign a DETECTOR software package (company tool). Thin wrapper kept for compatibility: same as
`python tools/build_package.py --module detector ...` (see that file for the rules).

    python tools/build_detector_package.py --key ~/.yolo-cam/signing.key [--notes "Fixes ..."] [--out dist/]
                                           [--detector detector/] [--allow-branch-mismatch]

Needs `cryptography` (pip install cryptography==44.0.0).
"""
import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("yolo_cam_build_package", Path(__file__).resolve().parent / "build_package.py")
_bp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bp)

REPO = _bp.REPO
BRANCH_VERSION_RE = _bp.BRANCH_VERSION_RE
git_branch = _bp.git_branch
load_private_key = _bp.load_private_key


def branch_check(version, branch):
    return _bp.branch_check(version, branch, "DETECTOR_VERSION")


def build(detector_dir, key, out_dir, notes=""):
    return _bp.build(detector_dir, key, out_dir, notes, "detector")


def main(argv=None):
    ap = _bp.parser(module="detector")
    ap.add_argument("--detector", dest="src_detector", default=None, help="detector source tree (default detector/)")
    a = ap.parse_args(argv)
    a.src = a.src or a.src_detector
    return _bp.run(a, "detector")


if __name__ == "__main__":
    sys.exit(main())
