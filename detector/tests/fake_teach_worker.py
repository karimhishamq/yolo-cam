"""Stands in for app.teach.worker in tests: argv = kind jdir. Behaviour via env FAKE_MODE (ok | hang | fail).
Spawns a python grandchild (no `sleep` binary needed) so the process-group kill can be checked on Linux."""
import json, os, subprocess, sys, time
from pathlib import Path


def emit(**kw):
    print("@@EV " + json.dumps(kw), flush=True)


jdir = Path(sys.argv[2]); mode = os.environ.get("FAKE_MODE", "ok")
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], stdin=subprocess.DEVNULL,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)   # (own stdio: the job pipe closes with the worker)
(jdir / "child.pid").write_text(str(child.pid))
emit(ev="state", state="preparing", phase="fake")
for i in range(1, 4):
    emit(ev="progress", done=i, total=3, phase=f"fake {i}/3")
if mode == "hang":
    time.sleep(120)
child.kill()
if mode == "fail":
    print("boom"); sys.exit(1)
emit(ev="done", result={"ok": True})
