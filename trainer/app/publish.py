"""Publishing model packages to the company update server (the trainer UI is the publishing/admin side).

The trainer never talks to a detector: it uploads the SAME package that "Export" downloads (app.export.build_package) to
the update server; detectors poll that server and their users decide whether to install it. Settings (env):
UPDATE_SERVER_URL (e.g. http://update-server:8900, later https://updates.example.com) and UPDATE_PUBLISH_KEY.

Model key: the stable name of a model LINE ("pen-mouse"). A retrained model gets a new manifest id but is published
under the same key, so detectors see it as release N+1 of that line. Default key = slug of the model name.
"""
import re

import httpx

KEY_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")


class PublishError(Exception):
    def __init__(self, status, msg):
        super().__init__(msg)
        self.status, self.msg = status, msg


def key_slug(name) -> str:
    """"Pen + Mouse" -> "pen-mouse" ([a-z0-9-], max 40). Same rule as the update server and trainlib.modelKey."""
    s = re.sub(r"[^a-z0-9]+", "-", str(name or "").lower()).strip("-")[:40].strip("-")
    return s or "model"


def enabled(cfg) -> bool:
    return bool(cfg.update_url and cfg.publish_key)


def status(cfg) -> dict:
    if enabled(cfg):
        return {"enabled": True, "server": cfg.update_url, "hint": None}
    missing = [n for n, v in (("UPDATE_SERVER_URL", cfg.update_url), ("UPDATE_PUBLISH_KEY", cfg.publish_key)) if not v]
    return {"enabled": False, "server": cfg.update_url or None,
            "hint": "Publishing is off: set " + " and ".join(missing) + " for the trainer (the company up script does this)."}


def _client(cfg, transport=None):
    return httpx.Client(base_url=cfg.update_url, transport=transport, follow_redirects=False,
                        timeout=httpx.Timeout(cfg.update_timeout_s, connect=5.0),
                        headers={"Authorization": f"Bearer {cfg.publish_key}", "User-Agent": "yolo-cam-trainer"})


def _call(cfg, method, path, transport=None, **kw):
    if not enabled(cfg):
        raise PublishError(503, status(cfg)["hint"])
    try:
        with _client(cfg, transport) as c:
            r = c.request(method, path, **kw)
    except httpx.HTTPError as e:
        raise PublishError(502, f"update server unreachable at {cfg.update_url} ({type(e).__name__}). Is it running?") from None
    try:
        body = r.json()
    except ValueError:
        body = None
    if r.status_code < 300 and isinstance(body, dict):
        return body
    msg = body.get("error") if isinstance(body, dict) else None
    if r.status_code == 401:
        raise PublishError(502, "the update server refused the publisher key (UPDATE_PUBLISH_KEY does not match)")
    if r.status_code in (400, 404, 409, 413, 422):
        raise PublishError(r.status_code, msg or f"update server answered HTTP {r.status_code}")
    raise PublishError(502, f"update server error (HTTP {r.status_code})" + (f": {msg}" if msg else ""))


def publish(cfg, zip_bytes: bytes, filename: str, key: str, notes: str, customers: list, transport=None) -> dict:
    data = {"key": key, "notes": notes or "", "customers": ",".join(customers or [])}
    return _call(cfg, "POST", "/api/updates/releases", transport, data=data, files={"file": (filename, zip_bytes, "application/zip")})


def releases(cfg, transport=None) -> dict:
    return _call(cfg, "GET", "/api/updates/releases", transport)


def unpublish(cfg, key: str, release: int, transport=None) -> dict:
    return _call(cfg, "DELETE", f"/api/updates/releases/{key}/{release}", transport)


def clients(cfg, transport=None) -> dict:
    return _call(cfg, "GET", "/api/updates/clients", transport)
