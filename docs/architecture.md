# yolo-cam architecture

Three independent modules. Each has its own Docker image and data volume, and each runs without the others.
Trainer and detector have **no runtime connection** (no shared volume, no HTTP calls between them). The only contract is
the **model package** the trainer exports and a detector installs. The **update server** (API only, no UI) moves
packages from the company to customers: the trainer publishes to it, detectors poll it.

```
 company                                                                customer network
 +----------------------+  POST package   +------------------------+    +-------------------------+
 | trainer  /train/     | --------------> | update server (API)    |    | detector  /detect/      |
 |  Publish / Published |  (publisher key)|  /api/updates/*        | <- |  polls: "anything new?" |
 |  / Customers views   | <-------------- |  volume update-data    | -- |  downloads on "Update   |
 |  volume trainer-data |  list, clients  +------------------------+    |  now" (client key)      |
 +----------------------+                   ^ outgoing HTTPS only        |  volume detector-data   |
                                            | from the customer side     +-------------------------+
         (company also runs a test detector next to the trainer, pointed at the same update server)
```
- Detectors only make **outgoing** requests to the update server; the company never connects into customer networks.
- Updates are **optional**: the detector shows "Update available", the customer presses "Update now" (or switches to any
  other published release in "Versions"). Nothing is installed automatically.
- Manual paths still exist: Export (download) + the detector's temporary Import button / support CLI.

## Detector (`detector/`, shipped to customers)
- FastAPI + uvicorn, port 8765, no torch. Code: `app/server.py` (API, WS), `app/detector.py` (pre/post-processing, ONNX),
  `app/registry.py` (installed models, LRU of loaded sessions), `app/package.py` (package format checks),
  `app/install_model.py` (installer: CLI + the code path of the import endpoint). UI: `web/` (served at `/detect/`, `/` redirects).
- API

| Method + path | Notes |
|---|---|
| WS `/api/detect/ws` | `{"type":"config","model":"fast"\|"accurate"\|"custom"\|"custom:<id>","conf":0.35,"exclude":[ids]}` + binary JPEG frames, one at a time. Reply `{w,h,ms,model,dets:[{x1,y1,x2,y2,conf,cls,name,poly}]}`; custom: `model:"custom", model_id, classes`; errors `{"error": "bad image"\|"image too large"\|"model loading"\|"custom model unavailable"\|"inference failed"}`. `custom` = newest installed. `exclude` = COCO ids, ignored for custom models. Frames: JPEG only, <= 8 MiB, <= 4096 px side, <= 16 MP; one inference at a time (all cores per frame). |
| GET `/api/detect/models` | `{models:[{id, kind:"coco"\|"custom", model_id?, name, version, classes:[..], imgsz, task, installed, ...}], default_custom, allow_import}` |
| GET `/api/detect/info` | `{service, api, ready, threads, builtin, allow_import, custom_models, default_custom}` |
| GET `/api/detect/health` | 200 `{ok:true}` once the built-in models are loaded, else 503 `{error}` |
| POST `/api/detect/models/import` | **temporary**, flag `DETECTOR_ALLOW_IMPORT`. Body = package zip (raw, or multipart field `file`), max `DETECTOR_MAX_IMPORT_MB` (200). 201 `{installed:{...}}`; 422 invalid package; 409 id already installed (`?replace=true` overwrites); 413 too large; 403 disabled. |
| DELETE `/api/detect/models/{id}` | **temporary**, same flag. `custom:<id>` or `<id>`; 400 for built-in COCO models; 404 unknown. |
| GET `/api/detect/updates` | `{enabled, detector_version, last_check, last_error, check_interval_s, applying, available:[offer...], models:[{key, model_id, name, installed_release, rollback_from, latest, releases:[{release, version, published, notes, package_bytes, package_sha256, installed}]}]}`. `enabled=false` (and empty lists) when `UPDATE_SERVER_URL` is empty. |
| POST `/api/detect/updates/check` | check now; 429 if the last check was < 5 s ago; 404 when updates are off. |
| POST `/api/detect/updates/{key}/apply` | optional JSON `{"release": N}` (default: latest offered; an older release = rollback). 201 `{installed, updates}`; 404 not offered / unpublished; 409 already installed or another apply running; 422 checksum mismatch or package invalid; 502 update server unreachable. Not gated by `DETECTOR_ALLOW_IMPORT`. |

`/api/detect/models` entries of update-installed models also carry `source:"update"`, `key`, `release`, `rollback_from`.
All POST/DELETE endpoints and the WebSocket refuse cross-site requests (`Origin` must match `Host`).

- Custom model registry (own volume, `DETECTOR_DATA`, default `/data`): `models/<id>/{model.onnx, manifest.json, install.json}`.
  Installs are staged in `models/.tmp-*` and renamed into place (atomic); the server reads the directory on demand, so
  installs/removals apply without a restart. Loaded sessions are cached (LRU, `CUSTOM_MODEL_CACHE`, default 3); input size
  comes from the ONNX input shape; class names from the manifest (checked against the ONNX metadata at install time).
- Install paths (one code path, `app.install_model.install`):
  - support CLI, always available: `docker exec -i yolo-cam-detector python -m app.install_model - < pkg.zip` (`--list`, `--remove ID`, `--replace`);
  - temporary UI button / import endpoint while `DETECTOR_ALLOW_IMPORT=1` (default). Set `0` to switch both off (403, controls hidden).
- **No authentication yet.** Whoever reaches the detector port can import/remove models. Publish on 127.0.0.1 or trusted networks only.
- Env: `DETECTOR_DATA`, `FAST_MODEL`, `ACCURATE_MODEL`, `DETECTOR_THREADS` (default: CPU count), `CUSTOM_MODEL_CACHE`,
  `DETECTOR_ALLOW_IMPORT` (default 1), `DETECTOR_MAX_IMPORT_MB` (default 200), `UPDATE_SERVER_URL` (empty = updates off),
  `UPDATE_CLIENT_KEY`, `UPDATE_CHECK_S` (default 21600; the server's `check_interval_s` overrides it; floor 10 s),
  `UPDATE_MAX_MB` (default 300). `DETECTOR_VERSION` (code constant in `app/__init__.py`, now "1.0.0") is reported on every check.
- Update client: `app/updates.py` (background task in the server lifespan: first check ~3 s after startup, then every
  interval, retry within 5 min after a failure; never crashes the app, errors are kept in `last_error`).

## Trainer (`trainer/`, company only)
- FastAPI, port 8800; heavy work in subprocesses (see [train-spec.md](train-spec.md)). UI: `web/` at `/train/` (`/` redirects), own camera handling and toast.
- Models: `/data/models/<id>/{model.onnx, best.pt, meta.json}` in its own volume. `GET/DELETE /api/train/models[/{id}]`,
  **`GET /api/train/models/{id}/export`** -> the package (download; `X-Model-Sha256` header). Nothing is "activated" anywhere.
- Publishing (`app/publish.py`; env `UPDATE_SERVER_URL`, `UPDATE_PUBLISH_KEY`; either empty -> Publish disabled with a hint):

| Method + path | Notes |
|---|---|
| GET `/api/train/publish` | `{enabled, server, hint}` |
| POST `/api/train/models/{id}/publish` | JSON `{key?, notes?, customers?:[..]}` -> builds the package with the Export code and uploads it. 201 = the release. Key default = slug of the model name. |
| GET `/api/train/publish/releases`, DELETE `/api/train/publish/releases/{key}/{release}`, GET `/api/train/publish/clients` | proxies to the update server with the publisher key |

  Errors: 503 not configured; 502 update server unreachable / refused the key / 5xx; 404/409/413/422 passed through with the
  server's message. UI (Results step): "Publish" per model (dialog: key, notes, customers), "Published" (Unpublish) and
  "Customers" (last check-in, detector version, installed key+release vs latest) sections.
- All trainer POST/PUT/PATCH/DELETE `/api/*` routes refuse cross-site requests (middleware; `Origin` must match `Host`).

## Update server (`update-server/`, company only, API only)
- FastAPI + uvicorn, port 8900, python:3.11-slim, no torch/onnxruntime. Own volume `update-data` (`UPDATE_DATA`, default `/data`):
  `releases/<key>/<release>/{package.zip, release.json}`, `releases/<key>/state.json` (last release number; numbers are
  never reused), `clients/<customer>.json`, `.tmp/` (uploads). Releases are staged and renamed into place (atomic).
- Auth: shared secrets, `Authorization: Bearer <key>`, compared with `hmac.compare_digest`.
  `UPDATE_PUBLISH_KEY` (publisher = the trainer) and `UPDATE_CLIENT_KEYS="customerA:key1,customerB:key2"`. The customer id
  is derived from the key (a client never names itself). Keys >= 16 characters; malformed config -> the server refuses to
  start; a missing key -> that role's routes answer 503 (health stays 200). Errors are JSON `{"error": ...}`.

| Method + path | Role | Notes |
|---|---|---|
| POST `/api/updates/releases` | publisher | multipart: `file` (zip, <= `UPDATE_MAX_PACKAGE_MB`, default 300; Content-Length required), `key` (default slug of the manifest name), `notes` (<= 500), `customers` (comma list; empty = all). Structural package check (zip with exactly model.onnx + manifest.json, safe names, sizes, manifest schema 1, sha256 of model.onnx). 201 = release.json + `warnings` (unknown customers). 409 if the same package (package_sha256) or the same model id is already published under this key. |
| GET `/api/updates/releases` | publisher | `{keys:[{key, latest, releases:[newest first]}], customers:[configured ids]}` |
| DELETE `/api/updates/releases/{key}/{release}` | publisher | unpublish (delete). Installed copies on detectors stay. |
| GET `/api/updates/clients` | publisher | `{clients:[{customer, last_seen, detector_version, installed:[{key, release, model_id, version}], ip, checks, configured}]}` |
| POST `/api/updates/check` | client | JSON `{detector_version, installed:[{key, release, model_id?, version?}]}` (POST: the list can be long). Records the check-in. Reply `{customer, server_time, check_interval_s, models:[offer], releases:[{key, installed_release, latest, releases:[...]}], software:null}` |
| GET `/api/updates/releases/{key}/{release}/package` | client | the zip of any release visible to this customer (latest or older); 404 otherwise. Header `X-Package-Sha256`. |
| GET `/api/updates/health` | - | `{ok, service, version, publish_configured, customers}` |

- `release.json`: `key, release, manifest{id, name, version, classes, imgsz, task, sha256, onnx_bytes}, package_sha256,
  package_bytes, notes, customers, published`.
- Visibility: a release is visible to a customer if its `customers` list is empty or contains it.
- Offers (`models`): per key, the latest visible release, if the client lacks the key (`kind:"new"`) or has an older
  release (`kind:"update"`, `installed_release`). Offer fields: `key, release, model_id, name, version, classes, imgsz, task,
  notes, package_bytes, package_sha256, published, kind, installed_release`.
- Release lists (`releases`): for every key the client has installed, all visible releases (newest first) + `latest`, so
  the customer can switch to any of them. Unpublished releases are not offered.

## Model key and release (identity across retraining)
- A retrained model gets a **new manifest id** (`m20261209-133357-pen-mouse` -> `m20261215-...-pen-mouse`). The publisher
  picks a stable **key** for the model line at publish time (default: slug of the model name, `[a-z0-9-]{1,40}`, e.g.
  `pen-mouse`). The update server numbers the publishes of a key 1, 2, 3...
- The detector records `{key, release, previous_release?, rollback_from?}` (plus `source:"update"`) in the model's
  `install.json` and reports `[{key, release, model_id, version}]` on every check.
- Apply (update or rollback): download to `models/.tmp-update-*.zip` in the data volume (streamed, capped at
  `UPDATE_MAX_MB` and the announced size) -> verify `package_sha256` from the offer -> the normal `install_model.install()`
  (full validation incl. ONNX test inference, atomic, `replace=True` for the same model id) -> **only then** remove the other
  installed model(s) of that key. On any failure the installed release stays untouched; the customer is never left with nothing.
- Several custom models per customer: each key is updated independently. Manually imported models (no key) are never
  touched by updates. A model removed by hand is offered again as "new".
- Rollback ("Versions" in the Detect UI): any visible release can be installed, older ones too; `install.json` gets
  `rollback_from`. The newer release is still shown as "Newer release available" (neutral wording). **Rollback needs the
  update server**: the package is downloaded again; no local copies of older releases are kept (for now).

## Security notes (update flow)
- Shared keys for now: one publisher key, one key per customer. Revoke a customer by removing its entry from
  `UPDATE_CLIENT_KEYS` and restarting the update server. Keys sit in `.env` (git-ignored) - treat it as a secret.
- Transport: HTTP on the internal compose network for the test setup. **TODO** before customers connect over the
  internet: HTTPS only (reverse proxy such as Caddy/nginx in front of port 8900, forwarding the client IP), rate limiting.
- **TODO(signing)**: sign packages at publish time and verify the signature on the detector against a pinned public key
  before extracting (`detector/app/install_model.validate_package`, `update-server/app/package.py`). Until then integrity =
  TLS (later) + the sha256 the server announces.
- **TODO(software-updates)**: the check reply has `software: null`; detector software releases (bug fixes, new versions)
  will be offered there and applied by a separate updater component, not by the detector process.
- Later (not designed yet): per-customer licensing/protection, collecting hard cases from customers.


## Model package (schema_version 1)
A zip with exactly these two members at the root, nothing else (no folders, no checkpoints such as `best.pt`, no images):

| Member | Content |
|---|---|
| `model.onnx` | YOLO ONNX export, static input `[1,3,imgsz,imgsz]`; end-to-end head `[1,N,6]` / `[1,N,38]` + protos (segment), or raw `[1,4+nc(+32),A]`. Ultralytics `names` metadata, if present, must equal `classes`. |
| `manifest.json` | see below |

```json
{"schema_version": 1, "id": "m20261210-143005-bottle", "name": "bottle", "version": "20261210.143005",
 "classes": ["bottle", "cup"], "imgsz": 480, "task": "segment", "created": "2026-12-10T14:30:05Z", "exported": "...Z",
 "base": "yolo26n-seg.pt", "metrics": {"mAP50_mask": 0.91, "...": 0}, "best_epoch": 12,
 "dataset_counts": {"train_images": 100, "val_images": 20, "per_class": {"bottle": {"train": 90, "val": 18}}},
 "sha256": "<hex sha256 of model.onnx>", "onnx_bytes": 9722136, "producer": "yolo-cam-trainer"}
```
- Required: `schema_version` (1), `id` (`[A-Za-z0-9][A-Za-z0-9._-]{0,79}`, also the install dir), `name`, `version`
  (string; the trainer derives it from the creation time), `classes` (unique names; class index = position), `imgsz`,
  `sha256`. `task` defaults to `segment`. Other keys are informational and kept.
- The installer rejects: non-zip / corrupt zip, encrypted or oversized members, any other member (checkpoints such as
  `.pt` get an explicit message), path traversal / absolute paths, missing members, bad manifest, sha256 mismatch, ONNX that
  does not load or fails a test inference, `imgsz` != ONNX input, classes != ONNX metadata / raw head class count, task != head.
- Same `id` = same model; reinstalling needs `--replace` (`?replace=true`). A retrained model gets a new id (the update
  server's model **key** links the releases of one model line, see above).

## Not yet (planned, not designed against)
- Detector **software** updates through the same channel (`software` in the check reply; separate updater component).
- Signed packages (TODO markers in `detector/app/install_model.py`, `update-server/app/package.py`).
- HTTPS deployment of the update server; per-customer licensing; collecting hard cases from customers.
- Customer builds can then set `DETECTOR_ALLOW_IMPORT=0` (updates are the official path).

## Compose
`compose.yaml`: `detector` (always) and the `company` profile (`trainer`, `update-server`). Volumes `detector-data`,
`trainer-data`, `update-data` (never shared). Every service: read-only rootfs, tmpfs, `cap_drop: ALL`, no-new-privileges,
non-root, memory limits (update server 256m), healthcheck, published on 127.0.0.1 only (`DETECT_PORT`, `TRAIN_PORT`,
`UPDATE_PORT`). The trainer gets `UPDATE_SERVER_URL=http://update-server:8900` + `UPDATE_PUBLISH_KEY`; the detector gets
`UPDATE_SERVER_URL` / `UPDATE_CLIENT_KEY` from `.env` (empty = updates off). `up.ps1 -Company` / `up.sh company` generate
`UPDATE_PUBLISH_KEY`, `UPDATE_CLIENT_KEY` and `UPDATE_CLIENT_KEYS=company-test:<that key>` once (kept afterwards) and point the
test detector at `http://update-server:8900`. Detector and trainer run fine when the update server is down or absent.
`down.ps1` / `down.sh` stop all profiles (volumes kept).
