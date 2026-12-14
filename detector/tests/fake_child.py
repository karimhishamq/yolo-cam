"""Stand-in for the detector child in launcher tests: serves GET /api/detect/health on 127.0.0.1:<port>.

Behaviour per running version from env FAKE_CHILD ("1.4.0=exit,1.5.0=hang"): exit = exit with code 3 after 0.3 s,
hang = never answer healthy. Anything else: healthy until SIGTERM."""
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

port = int(sys.argv[1])
running = os.environ.get("DETECTOR_RUNNING", "builtin")
mode = dict(x.split("=", 1) for x in (os.environ.get("FAKE_CHILD") or "").split(",") if "=" in x).get(running, "ok")
if mode == "exit":
    time.sleep(0.3)
    sys.exit(3)


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        ok = mode != "hang" and self.path == "/api/detect/health"
        body = (b'{"ok": true, "running": "%s"}' % running.encode()) if ok else b'{"ok": false}'
        self.send_response(200 if ok else 503)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


HTTPServer(("127.0.0.1", port), H).serve_forever()
