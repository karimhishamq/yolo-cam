"""Publish / list / unpublish detector or trainer software packages on the update server (company tool, standard library
only).

    python tools/publish_package.py --server http://localhost:18083 dist/yolo-cam-trainer-V2.zip [--notes ".."] [--customers a,b]
    python tools/publish_package.py --server ... --module trainer --list
    python tools/publish_package.py --server ... --module detector --unpublish V2

The module of an upload is read from the zip's manifest.json ("kind"; --module, if given, must match). --list and
--unpublish need --module (default detector). Customers (--customers) only apply to detector versions: trainer versions are
company-internal (only the trainer, with the publisher key, can see and download them).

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
import zipfile
from pathlib import Path

ROUTES = {"detector": "/api/updates/software", "trainer": "/api/updates/trainer-software"}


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


def package_kind(path):
    """'kind' from the package's manifest.json (unverified: the server and the installations verify the signature)."""
    try:
        with zipfile.ZipFile(path) as z:
            k = json.loads(z.read("manifest.json").decode("utf-8")).get("kind")
    except (OSError, KeyError, ValueError, zipfile.BadZipFile, AttributeError) as e:
        sys.exit(f"cannot read manifest.json from {path}: {e}")
    if k not in ROUTES:
        sys.exit(f"{path}: unknown package kind {k!r}")
    return k


def main(argv=None, default_module=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("package", nargs="?", help="package zip from tools/build_package.py")
    ap.add_argument("--module", choices=sorted(ROUTES), default=default_module,
                    help="detector | trainer (uploads: taken from the zip; --list / --unpublish: default detector)")
    ap.add_argument("--server", default=os.environ.get("PUBLISH_SERVER_URL", ""), help="update server URL")
    ap.add_argument("--key-env", default="UPDATE_PUBLISH_KEY", help="environment variable holding the publisher key")
    ap.add_argument("--notes", default="")
    ap.add_argument("--customers", default="", help="comma list of customer ids (empty = all; detector versions only)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--unpublish", metavar="VERSION", help="version name to unpublish, e.g. V2")
    a = ap.parse_args(argv)
    server = a.server.rstrip("/")
    key = (os.environ.get(a.key_env) or "").strip()
    if not server or not key:
        sys.exit(f"need --server (or PUBLISH_SERVER_URL) and the publisher key in ${a.key_env}")
    if a.list or a.unpublish:
        base = server + ROUTES[a.module or "detector"]
        if a.list:
            st, body = call("GET", base, key)
        else:
            st, body = call("DELETE", f"{base}/{urllib.parse.quote(a.unpublish)}", key)
    else:
        if not a.package:
            sys.exit("give a package zip, --list or --unpublish VERSION")
        kind = package_kind(a.package)
        if a.module and a.module != kind:
            sys.exit(f"{a.package} is a {kind} package, not a {a.module} package")
        if kind == "trainer" and a.customers:
            sys.exit("--customers does not apply to trainer versions (company-internal)")
        q = urllib.parse.urlencode({k: v for k, v in (("notes", a.notes), ("customers", a.customers)) if v})
        st, body = call("POST", server + "/api/updates/software" + ("?" + q if q else ""), key, Path(a.package).read_bytes(),
                        "application/zip")
    print(json.dumps(body, indent=1))
    return 0 if 200 <= st < 300 else 1


if __name__ == "__main__":
    sys.exit(main())
