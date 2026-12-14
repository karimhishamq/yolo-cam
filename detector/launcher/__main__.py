"""python -m launcher   (container CMD; see launcher/supervisor.py)"""
import sys

from .supervisor import from_env, log

sup = from_env()
log(f"base {sup.base or '-'}, built-in version {sup.builtin_version or '-'}, software updates "
    + ("on" if sup.pub else f"off ({sup.pub_error or 'no DETECTOR_SOFTWARE_PUBKEY'})"))
sys.exit(sup.run())
