"""Publish / list / unpublish DETECTOR software packages (company tool). Thin wrapper kept for compatibility: same as
`python tools/publish_package.py --module detector ...` (see that file).

    python tools/publish_detector.py --server http://localhost:18083 dist/yolo-cam-detector-V2.zip [--notes ".."] [--customers a,b]
    python tools/publish_detector.py --server ... --list
    python tools/publish_detector.py --server ... --unpublish V2
"""
import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location("yolo_cam_publish_package", Path(__file__).resolve().parent / "publish_package.py")
_pp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pp)

if __name__ == "__main__":
    sys.exit(_pp.main(default_module="detector"))
