"""Teaching job subprocess: python -m app.teach.worker {select|propagate} <job_dir>
Emits '@@EV {json}' lines. Only the propagate kind imports torch/ultralytics (lazily, in app.teach.propagate)."""
import json
import sys
from pathlib import Path

from .config import TeachConfig
from .util import read_json


def emit(**kw):
    print("\n@@EV " + json.dumps(kw), flush=True)      # leading newline: progress bars on the shared pipe have none


def run_select(jdir: Path):
    from . import selection
    cfg = TeachConfig.from_env()
    p = read_json(jdir / "params.json")
    emit(ev="state", state="preparing", phase="selecting frames")
    sdir = cfg.objects / p["object_id"] / "sessions" / p["session_id"]
    cnt = selection.run_selection(sdir, p.get("params"), lambda d, t, ph=None: emit(ev="progress", done=d, total=t, phase=ph or "selecting frames"))
    emit(ev="done", result=cnt)


def main(argv):
    kind, jdir = argv[1], Path(argv[2])
    if kind == "select":
        run_select(jdir)
    elif kind == "propagate":
        from .propagate import run_propagate
        run_propagate(jdir, emit)
    else:
        raise SystemExit(f"unknown job kind {kind}")


if __name__ == "__main__":
    main(sys.argv)
