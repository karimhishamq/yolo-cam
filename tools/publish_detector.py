"""Publish / list / unpublish detector software packages on the update server (company tool, standard library only).

    python tools/publish_detector.py --server http://localhost:18083 dist/yolo-cam-detector-V2.zip [--notes ".."] [--customers a,b]
    python tools/publish_detector.py --server ... --list
    python tools/publish_detector.py --server ... --unpublish V2

Publisher key: env UPDATE_PUBLISH_KEY (the same key the trainer uses), or --key-env NAME to read another variable.
Server: --server or env PUBLISH_SERVER_URL. Empty customers = visible to all customers.
"""
import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def call(method, url, key, data=None, ctype=None):
    req = urllib.request.Request(url, data=data, method=method, headers={"Authorization": f"Bearer {key}"})
    if ctype:
        req.add_header("Content-Type", ctype)
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read() or b"null")
        except ValueError:
            body = None
        return e.code, body


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("package", nargs="?", help="package zip from tools/build_detector_package.py")
    ap.add_argument("--server", default=os.environ.get("PUBLISH_SERVER_URL", ""), help="update server URL")
    ap.add_argument("--key-env", default="UPDATE_PUBLISH_KEY", help="environment variable holding the publisher key")
    ap.add_argument("--notes", default="")
    ap.add_argument("--customers", default="", help="comma list of customer ids (empty = all)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--unpublish", metavar="VERSION", help="version name to unpublish, e.g. V2")
    a = ap.parse_args(argv)
    server = a.server.rstrip("/")
    key = (os.environ.get(a.key_env) or "").strip()
    if not server or not key:
        sys.exit(f"need --server (or PUBLISH_SERVER_URL) and the publisher key in ${a.key_env}")
    base = server + "/api/updates/software"
    if a.list:
        st, body = call("GET", base, key)
    elif a.unpublish:
        st, body = call("DELETE", f"{base}/{urllib.parse.quote(a.unpublish)}", key)
    else:
        if not a.package:
            sys.exit("give a package zip, --list or --unpublish VERSION")
        q = urllib.parse.urlencode({k: v for k, v in (("notes", a.notes), ("customers", a.customers)) if v})
        st, body = call("POST", base + ("?" + q if q else ""), key, Path(a.package).read_bytes(), "application/zip")
    print(json.dumps(body, indent=1))
    return 0 if 200 <= st < 300 else 1


if __name__ == "__main__":
    sys.exit(main())
