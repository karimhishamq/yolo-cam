"""python -m launcher [--module detector|trainer]   (container CMD; see launcher/supervisor.py)

Module default: env LAUNCHER_MODULE, else detector."""
import argparse
import sys

from .modules import MODULES
from .supervisor import from_env, log

ap = argparse.ArgumentParser(prog="python -m launcher", description="yolo-cam launcher (detector / trainer)")
ap.add_argument("--module", choices=sorted(MODULES), default=None, help="module to run (default: env LAUNCHER_MODULE or detector)")
a = ap.parse_args()
sup = from_env(module=a.module)
p = sup.module.prefix
log(f"{sup.module.kind}: base {sup.base or '-'}, built-in version {sup.builtin_version or '-'}, software updates "
    + ("on" if sup.pub else f"off ({sup.pub_error or f'no {p}_SOFTWARE_PUBKEY'})"))
sys.exit(sup.run())
