# yolo-cam architecture

Three independent modules. Each has its own Docker image and data volume, and each runs without the others.
Trainer and detector have **no runtime connection** (no shared volume, no HTTP calls between them). There are two
contracts: the **model package** the trainer exports/publishes and a detector installs, and the **submission** (a taught
object's labelled frames) a detector sends and the trainer imports. The **update server** (API only, no UI) carries both:
detectors send submissions to it and poll it for models; the trainer imports submissions from it and publishes to it.

```
 company                                                                    customer network
 +--------------------------+ GET/DELETE submissions +-----------------------+    +----------------------------+
 | trainer  /train/         | <--------------------- | update server (API)   | <- | detector  /detect/         |
 |  Objects (imported)      |  (publisher key)       |  /api/updates/*       |    |  Teach a new object:       |
 |  Train (manual start)    |                        |  submissions/<cust>/  |    |  Record > Select > Outline |
 |  Results: Export,        | ---------------------> |  releases/<key>/      |    |  (SAM2 subprocess) >       |
 |  Publish, Published,     |  POST package          |  volume update-data   |    |  Review > Send ----------> | POST submission
 |  Customers               |                        +-----------------------+    |  Detect: polls "anything   |  (client key)
 |  volume trainer-data     |                          ^ outgoing HTTPS only   -- |  new?", "Update now"       |
 +--------------------------+                          | from the customer side   |  volume detector-data      |
                                                                                  +----------------------------+
         (company also runs a test detector next to the trainer, pointed at the same update server)
```
Flow: detector Teach -> Send (`POST /api/updates/submissions`, receipt checked: id + SHA-256, then local data deleted) ->
update server stores it -> trainer imports it (poll every `SUBMISSIONS_POLL_S`, default 60 s, or "Check for new objects"),
then deletes it on the update server -> the company trains by hand -> Publish -> detectors see "Update available".

- Detectors only make **outgoing** requests to the update server; the company never connects into customer networks.
- Updates are **optional**: the detector shows "Update available", the customer presses "Update now" (or switches to any
  other published release in "Versions"). Nothing is installed automatically.
- Manual paths still exist: Export (download) + the detector's temporary Import button / support CLI.

## Detector (`detector/`, shipped to customers)
- FastAPI + uvicorn, port 8765. The detection process never imports torch (onnxruntime only); torch/Ultralytics are only
  used by the teaching subprocesses (below). Code: `app/server.py` (API, WS), `app/detector.py` (pre/post-processing, ONNX),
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
| GET `/api/detect/system` | detector software (System updates tab): `{enabled, reason, version, builtin_version, base, running:"builtin"\|"V<n>", installed:[{version, requires_base, created, notes, installable, reason}], available:[{version, requires_base, notes, published, package_sha256, package_bytes, installed, installable, reason}], update_available, last_failure:{version, reason, time, rolled_back_to}\|null, previous, switching:{target, since, phase:"requested"\|"starting"}\|null, applying, server, last_check, check_error, switch_timeout_s}` |
| POST `/api/detect/system/check` | check the update server now (the same check as model updates); 404 without `UPDATE_SERVER_URL` |
| POST `/api/detect/system/apply` | `{"version": "V<n>"\|"builtin"}` -> download (if not installed) + verify + stage, then a switch request to the launcher; **202** `{switching_to, request, system}`. 409 teaching job running / switch in progress / already running / other base / updates off; 404 not offered; 422 bad version, checksum or signature; 502 server unreachable; 503 no update server for a download |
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
  `UPDATE_MAX_MB` (default 300). `DETECTOR_VERSION` (code constant in `app/__init__.py`, now "V1" = the name of the branch it is released from, see "Software updates") is reported on every check and is the version of packages built from the tree.
- Update client: `app/updates.py` (background task in the server lifespan: first check ~3 s after startup, then every
  interval, retry within 5 min after a failure; never crashes the app, errors are kept in `last_error`). The same check
  carries `detector_base` + `software_running` and feeds the reply's `software` list to `app/software.py`.
- Software updates env: `DETECTOR_SOFTWARE_PUBKEY` (empty = off), `DETECTOR_SWITCH_TIMEOUT_S` (60), `DETECTOR_SWITCH_GRACE_S`
  (10), `DETECTOR_STOP_TIMEOUT_S` (8), `DETECTOR_SOFTWARE_KEEP` (5), `DETECTOR_SOFTWARE_MAX_MB` (50); set by the launcher for
  its child: `DETECTOR_LAUNCHER=1`, `DETECTOR_RUNNING`, `DETECTOR_BUILTIN_VERSION`, `DETECTOR_BASE`, `DETECTOR_WEB`.

### Teach a new object (`detector/app/teach/`, UI tab "Teach a new object")
Ported from the trainer (same store layout, frame selection, SAM2 seed + propagation, review). Steps: Objects -> Record
(session 1 train; session 2 val on a different background) -> Select -> Outline -> Review -> **Send**.
- Processes: the detection process (FastAPI + onnxruntime) only routes requests. SAM2 runs in `python -m
  app.teach.sam_server` (persistent, JSON lines over stdin/stdout, released after `SAM_IDLE_S` idle seconds and before
  every job) and in job workers `python -m app.teach.worker select|propagate <job_dir>` (own process group, `@@EV` event
  lines, one job at a time, restart -> `interrupted`). SAM2: `sam2.1_t.pt` (MobileSAM `mobile_sam.pt` fallback), baked
  into the image under `/weights` (retrying download in the `sam-weights` build stage). Memory limit 4g because of this.
- Data: `/data/teach/` (`TEACH_DATA`): `objects/<oid>/{object.json, sessions/<sid>/{raw,selected,thumbs,labels}/...}`,
  `jobs/<id>/`, `.outbox/` (submission zip while sending), `sent.json` (last 100 sent objects, for the "Sent" list).
- Limits (as in the trainer): 5 objects, 400 frames per session, JPEG checks on upload.
- Enabled only when `DETECTOR_TEACH` != 0 **and** `UPDATE_SERVER_URL` + `UPDATE_CLIENT_KEY` are set (sending is the only
  way out). Otherwise every route except `/status` answers 503 with the reason and the UI tab shows it.
- Opening the tab stops live detection (one camera stream at a time).
- All POST/PATCH/DELETE teach routes refuse cross-site requests (`Origin` must match `Host`).

| Method + path (prefix `/api/detect/teach`) | Notes |
|---|---|
| GET `/status` | `{enabled, reason, server, active_job, sam, limits{max_objects, max_frames, min_frames}, sent}` |
| POST/GET `/objects`, GET/PATCH/DELETE `/objects/{oid}` | create `{name}` (1-40 chars `[A-Za-z0-9 _.-]`), list, detail, rename, delete (409 while a job uses it) |
| POST `/objects/{oid}/sessions` `{role}`, GET/DELETE `.../sessions/{sid}` | role `train` / `val` |
| POST `.../sessions/{sid}/frames` | multipart `file` (JPEG) + `t` (ms), repeated; 400 frames max |
| POST `.../finish` `{auto_select}`, POST `.../select`, GET `.../selection` | finish recording; frame selection job |
| GET `.../frames?set=`, `.../frames/{fid}.jpg`, `.../thumbs/{fid}.jpg`, `.../preview/{fid}.jpg?w=` | images (preview = with outline) |
| POST `.../seed` `{frame_id, points:[{x,y,label}], extra}`, GET `.../seeds` | SAM2 click outline (synchronous, SAM process) |
| POST `.../propagate` | propagation job (SAM2 video predictor) |
| GET `.../labels`, PATCH `.../labels/{fid}` `{status}`, POST `.../labels/bulk` `{fids, status}` | review |
| GET `/objects/{oid}/send` | what would be sent `{train, val, frames, bytes, server}` |
| POST `/objects/{oid}/send` | build + upload + verify; 201 `{sent:{submission_id, name, sent, received, frames, train, val, bytes, sha256}}` and the object is deleted locally. 409 job running / earlier version already received (press again); 413 too large; 422 nothing usable; 502 server unreachable, key refused or receipt mismatch (nothing deleted); 503 sending not configured |
| GET `/sent` | `{sent:[...]}` newest first |
| GET `/jobs`, GET `/jobs/{id}`, GET `/jobs/{id}/events` (SSE), POST `/jobs/{id}/cancel` | teaching jobs |
| GET `/sam`, POST `/sam/stop` | SAM process status / release it |

Send details: the zip is built deterministically (fixed timestamps, sorted members) in `.outbox/` and always removed
afterwards. The submission id (uuid4) is stored in `object.json` until a receipt arrives, so a retry after a lost reply
reuses it: a 409 from the server with the same id and the same SHA-256 counts as received. A 409 with the same id but a
different SHA-256 (the object changed after the lost reply) forgets the id; the next Send uses a new one.
TODO(privacy): consent notice before Send (not implemented; owner decision).

## Trainer (`trainer/`, company only)
- FastAPI, port 8800; heavy work in subprocesses (see [train-spec.md](train-spec.md)). UI: `web/` at `/train/` (`/` redirects),
  tabs like the detector's: **Train**, **Backgrounds** (`#backgrounds`, background photo library, V6) and **System
  updates** (`#updates`, trainer software updates, see "Software updates" below). The Train tab has three pages: **Objects** (imported customer objects, read-only: customer, name, received, frame/label counts, thumbnails,
  delete, "Check for new objects"), **Train** (dataset build + training, started by hand), **Results** (models, Export,
  Publish, Published, Customers). No camera, no SAM: recording and labelling moved to the detector.
- Import (`app/submissions.py`; uses `UPDATE_SERVER_URL` + `UPDATE_PUBLISH_KEY`): every `SUBMISSIONS_POLL_S` (default 60;
  0 = button only) and on `POST /api/train/submissions/check` it lists the update server's submissions, downloads each
  new one to `/data/.incoming/` (SHA-256 must match the listing and the `X-Submission-Sha256` header), validates it
  again, converts it into `/data/objects/<oid>/` (the layout `dsbuild` consumes; `customer`, `class_name`,
  `submission_id`, `received` in object.json), records it in `/data/imports.json` and then **deletes it on the update
  server** (the update server is a mailbox, not an archive). Idempotent: an id already in imports.json is only deleted
  remotely, never imported twice. `GET /api/train/submissions` = importer status.
- Duplicate names: on import every object gets a name no other trainer object has (case-insensitive): "pen" if free,
  else "pen2", else "pen3", ... (`submissions.unique_name`); the name the customer typed is kept as `taught_name`. That
  name is the class name in the dataset and the published model. `dsbuild` numbers repeats the same way as a safety net. The Publish dialog's customers field is prefilled with
  the customers whose objects are in the model's dataset (`customers` in the dataset's build.json), still editable.
- Background photo library (V6, `app/library.py`, `app/libfetch.py`, `app/library_api.py`, UI `web/train-library.js`):
  `/data/library/{index.json, photos/<id>.jpg, thumbs/<id>.jpg}`. Photos come from Megalith-10m (Flickr, CC0 / Public
  Domain Mark as labelled by the uploaders - labels can be wrong, legal check before selling) through a `library` job
  (outgoing HTTPS to `datasets-server.huggingface.co` and `*.staticflickr.com` only, generic User-Agent, nothing about
  the company or customers is sent). They are reviewed by hand (pending -> approved / rejected; the pre-filter puts
  people / graphics into `filtered`) and used only inside the trainer (dataset builds, train split). Never part of a
  model package; the detector is unchanged. Details: train-spec section 12.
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
- Trainer software updates (`app/software.py`, "System updates" tab; same mechanism as the detector's, see "Software updates"):

| Method + path | Notes |
|---|---|
| GET `/api/train/system` | same fields as `/api/detect/system` plus `job_running:{id, type, name, phase}\|null`, `blocked` (text while a job runs, else null), `checking`, `check_interval_s` |
| POST `/api/train/system/check` | lists the trainer versions on the update server now (`GET /api/updates/trainer-software`, publisher key) -> the view. 503 no update server / publisher key; 502 unreachable or key refused |
| POST `/api/train/system/apply` | `{"version": "V<n>"\|"builtin"}` -> **202** `{switching_to, request, system}`. **409 while a trainer job runs** (dataset build, training, benchmark: a switch never kills a job), switch in progress, already running, other base, updates off; 404 not offered; 422 bad version / checksum / signature / not a trainer package; 502; 503 |

  While a switch is prepared (download) or requested / being tried by the launcher, `JobManager.start_guard` refuses new
  jobs (409 "the trainer software is switching ..."); the check for running jobs and the switch request are made under the
  job manager's lock, so a job cannot slip in between. Env: `TRAINER_SOFTWARE_PUBKEY` (empty = off), `TRAINER_SWITCH_TIMEOUT_S`
  (60), `TRAINER_SOFTWARE_CHECK_S` (3600; 0 = button only), `TRAINER_SOFTWARE_KEEP` (5), `TRAINER_SOFTWARE_MAX_MB` (50);
  set by the launcher: `TRAINER_LAUNCHER`, `TRAINER_RUNNING`, `TRAINER_BUILTIN_VERSION`, `TRAINER_BUILTIN_DIR`, `TRAINER_WEB`,
  `TRAINER_BASE`. `GET /api/train/health` also returns `version` and `running`.
- Stopping the trainer (`docker stop`, or the launcher stopping the trainer process for any reason): uvicorn runs with
  `--timeout-graceful-shutdown 5` (open progress streams do not block it), then the app's shutdown handler
  (`JobManager.shutdown`) sends SIGTERM to a running job's worker process group (SIGKILL after `kill_grace_s`), waits for
  it and records the job as `interrupted` ("The trainer stopped while this job was running.", resumable from its last
  checkpoint). Before, the workers (own process groups) were simply killed with the container and the job was marked
  interrupted at the next start. If the app does not finish within the launcher's stop timeout (`TRAINER_STOP_TIMEOUT_S`,
  20 s) the launcher kills the app's process group; the job's workers (own sessions) are then killed when the container
  stops (tini exits), and the job is marked interrupted at the next start as before. Compose `stop_grace_period: 40s`.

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
| POST `/api/updates/check` | client | JSON `{detector_version, installed:[{key, release, model_id?, version?}]}` (POST: the list can be long). Records the check-in. Also `detector_base`, `software_running`. Reply `{customer, server_time, check_interval_s, models:[offer], releases:[{key, installed_release, latest, releases:[...]}], software:{current, base, available:[{version, requires_base, notes, published, package_sha256, package_bytes}]}}` (all detector versions visible to the customer; the detector decides what its base can run) |
| GET `/api/updates/releases/{key}/{release}/package` | client | the zip of any release visible to this customer (latest or older); 404 otherwise. Header `X-Package-Sha256`. |
| POST `/api/updates/software` | publisher | software package of the detector **or the trainer** (kind from its manifest): raw zip body (`Content-Type: application/zip`, Content-Length, <= `UPDATE_MAX_SOFTWARE_MB` 50), query `notes`, `customers` (comma list; empty = all; detector only, 422 for a trainer package). Structural check (same rules as launcher/swpkg.py, below); signature verified only if `UPDATE_SOFTWARE_PUBKEY` is set. Stored at `software/<kind>/<version>/{package.zip, release.json}` (release.json has `kind`). 201 release + `warnings`; 409 version already published (per kind: detector V2 and trainer V2 coexist); 422 invalid. |
| GET `/api/updates/software` | publisher | detector versions: `{versions:[release.json newest first], customers, signature_check}` |
| DELETE `/api/updates/software/{version}` | publisher | unpublish a detector version (installed copies on detectors stay) |
| GET `/api/updates/software/{version}/package` | client | the zip of a detector version visible to this customer (any, older too); 404 otherwise. Header `X-Package-Sha256`. |
| GET `/api/updates/trainer-software` | publisher | trainer versions `{versions:[release.json newest first], signature_check}` (the trainer's System updates tab) |
| DELETE `/api/updates/trainer-software/{version}` | publisher | unpublish a trainer version |
| GET `/api/updates/trainer-software/{version}/package` | publisher | the trainer package (header `X-Package-Sha256`). Client keys get **401** on every trainer route: customers never see or download trainer code, and the check reply's `software` lists detector versions only. |
| POST `/api/updates/submissions` | client | taught object from a detector: raw zip body, `Content-Type: application/zip`, Content-Length required, <= `UPDATE_MAX_SUBMISSION_MB` (500). Validated (format below), stored atomically at `submissions/<customer>/<id>/{submission.zip, meta.json}`. 201 `{submission_id, sha256, bytes, received, customer}`. 409 duplicate id (same customer: with the stored `sha256`, so a detector can confirm a lost reply; another customer: without). 411/413/415/422 (`invalid submission: ...`). |
| GET `/api/updates/submissions` | publisher | `{submissions:[meta...]}` (customer, submission_id, object, counts, sha256, bytes, received, detector_version, fetched, downloads) |
| GET `/api/updates/submissions/{customer}/{id}/package` | publisher | the zip, header `X-Submission-Sha256`; records `fetched` / `downloads` |
| DELETE `/api/updates/submissions/{customer}/{id}` | publisher | delete (the trainer does this after a verified import) |
| GET `/api/updates/health` | - | `{ok, service, version, publish_configured, customers, submissions}` |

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
- Detector and trainer software packages are signed (ed25519, one company key pair held by a person, see "Software
  updates"). Trainer packages are only reachable with the publisher key.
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
 "sha256": "<hex sha256 of model.onnx>", "onnx_bytes": 9722136, "producer": "yolo-cam-trainer",
 "thresholds": {"bottle": 0.52, "cup": 0.31},
 "threshold_info": {"basis": "validation_session", "method": "...", "default": 0.35, "min_instances": 8, "val_images": 40,
                    "classes": {"bottle": {"threshold": 0.52, "precision": 0.93, "recall": 0.88, "f1": 0.9,
                                           "val_instances": 20, "status": "ok", "basis": "validation_session",
                                           "plateau": [0.31, 0.74], "capped": false}, "...": {}}}}
```
- Required: `schema_version` (1), `id` (`[A-Za-z0-9][A-Za-z0-9._-]{0,79}`, also the install dir), `name`, `version`
  (string; the trainer derives it from the creation time), `classes` (unique names; class index = position), `imgsz`,
  `sha256`. `task` defaults to `segment`. Other keys are informational and kept.
- The installer rejects: non-zip / corrupt zip, encrypted or oversized members, any other member (checkpoints such as
  `.pt` get an explicit message), path traversal / absolute paths, missing members, bad manifest, sha256 mismatch, ONNX that
  does not load or fails a test inference, `imgsz` != ONNX input, classes != ONNX metadata / raw head class count, task != head.
- **Per-object thresholds** (optional, trainer V5+): `thresholds` = `{class name: confidence}`, `threshold_info` = how they
  were measured (see train-spec 4.4). Absent in models trained before V5 or when the computation failed.
  **Compatibility decision**: both keys are *top-level optional* keys. Every detector validator shipped so far (V1-V4:
  `detector/app/package.py`, unchanged since the update-server commit) and the update server's validator copy the
  manifest with `dict(m)` and only check the keys they know - unknown keys are kept, never rejected. So a V1-V4 detector
  installs a V5 package unchanged and ignores the thresholds (Conf slider for all objects, as before); the update server
  stores it as-is. (Tested: `detector/tests/test_thresholds.py` validates a V5 manifest with a frozen copy of the V1-V4
  validator, `legacy_package_v4.py`.) The V5 detector normalises `thresholds` leniently: entries for unknown classes,
  non-numbers or NaN are dropped, values clamped to 0.01..0.99 - a bad optional hint is never a reason to refuse a model.
- Detector behaviour (V5): for a custom model with thresholds, class c is shown when
  `score >= clamp(t_c + (slider - 0.35), 0.05, 0.95)` - at the default slider position (0.35) the computed thresholds
  apply exactly, moving the slider shifts every object by the same amount. Classes without a value use the slider.
  Server-side: decode at the lowest effective threshold, then filter per class (before mask work; NMS, `MAX_MASKS`,
  exclude unchanged). The WS config may carry `slider` next to `conf`: when the stabiliser asks for `conf = slider x
  low-factor`, every per-class threshold is scaled by the same `conf/slider` (old clients send no `slider` -> factor 1).
  COCO models and custom models without thresholds behave exactly as before. `GET /api/detect/models` exposes
  `thresholds` per custom model (null if none) and the client tracker uses the same per-class thresholds for its
  show/hold hysteresis.
- Per-object sliders (detector V6): Settings lists one slider (0.05..0.95) per class of the selected custom model, starting
  at its automatic value (rule above; the slider value for models without thresholds). Moving one makes it a manual
  value ("manual" mark, "auto" resets one, "Reset all to automatic" all); manual values are not shifted by the Conf
  slider. Stored in localStorage `yc_objconf:key:<update key>` (update-managed models: survives new releases of the
  line), else `yc_objconf:name:<model name>`, as `{class name: value}`; names the model no longer has are ignored.
  The WS config carries them as optional `class_conf: {class name: value}` (sent with `conf`; absent = none, old pages
  behave exactly as before): the server uses `clamp(value, 0.05, 0.95) x conf/slider` for listed classes and the rule
  above for the others; unknown names / non-numbers are ignored; COCO models ignore it. The tracker gets the same
  effective value per class. COCO models have no per-object list.
- Same `id` = same model; reinstalling needs `--replace` (`?replace=true`). A retrained model gets a new id (the update
  server's model **key** links the releases of one model line, see above).

## Submission (schema_version 1, detector -> update server -> trainer)
A zip with exactly these members (no directories, nothing else, no `..`/absolute paths, not encrypted, no duplicates):

| Member | Content |
|---|---|
| `submission.json` | <= 1 MiB, see below |
| `<role>/frames/<fid>.jpg` | role `train` or `val`, fid `^\d{1,8}$`; JPEG (starts with `FF D8 FF`), <= 5 MiB; <= 400 frames per role |
| `<role>/labels/<fid>.json` | <= 256 KiB; exactly one per frame and vice versa |

```json
{"schema_version": 1, "submission_id": "3f0c2a8e-1b7d-4c55-9a40-2f1e0d9c7b11",
 "object": {"name": "bottle", "class_name": "bottle"}, "detector_version": "V1", "created": "2026-12-13T10:00:00Z",
 "sessions": [{"role": "train", "frames": [{"fid": "000012", "w": 960, "h": 540}]}, {"role": "val", "frames": [...]}],
 "counts": {"train": 50, "val": 20, "frames": 70}}
```
Label: `{fid, polygon:[[x,y],...] (3-400 points, in pixels), bbox, area, status:"auto"|"accepted", flags:[...], w, h
(64-4096), seed?, score?, edited?, manual?}`. Only usable labels are sent (same rule as the trainer's dataset build:
accepted, or auto without the `too_large` flag; auto + `too_large` is invalid). The `train` session is required (>= 1
frame), `val` is optional. The submission id is a lowercase uuid chosen by the detector; the customer comes from the
client key, never from the zip. All three modules validate the same rules (detector builds, update server checks on
upload, trainer checks again before import).

## Software updates (detector + trainer: launcher + signed code packages)
Owner decisions: a version is a small **code package** (a module's `app/` and `web/` only; no libraries, no models), all
versions live on the update server, **no helper container and no Docker socket**: the module downloads into its own volume
and its in-container supervisor (the **launcher**) restarts the module's process on it, with automatic fallback. The
detector and the trainer use the SAME launcher and package format; everything below is written for the detector and holds
for the trainer with these differences (`launcher/modules.py`):

| | detector | trainer |
|---|---|---|
| manifest `kind` / version constant | `detector` / `DETECTOR_VERSION` in `app/__init__.py` | `trainer` / `TRAINER_VERSION` |
| required files | `app/__init__.py`, `app/server.py` | `app/__init__.py`, `app/main.py` |
| child | `uvicorn app.server:app` on 8765 (+ `--ws-max-size 8388608 --no-access-log --no-server-header`) | `uvicorn app.main:app` on 8800 (+ `--log-level warning --timeout-graceful-shutdown 5`) |
| health | `/api/detect/health` | `/api/train/health` |
| env prefix (`<P>_SOFTWARE_PUBKEY`, `<P>_BASE`, `<P>_SWITCH_TIMEOUT_S`, ...) | `DETECTOR` | `TRAINER` |
| data volume / stop timeout | `DETECTOR_DATA` (/data) / 8 s | `DATA_DIR` (/data) / 20 s |
| base id | `py..-ort..-ul..-<hash of Dockerfile, requirements.txt, requirements-teach.txt, launcher>` | `py..-ul..-<hash of Dockerfile, launcher, kind>` |
| versions offered by | the update check (client key), per customer | `GET /api/updates/trainer-software` (publisher key), company-internal |
| switch blocked while | a teaching job runs | a dataset build / training / benchmark runs (never killed) |

A package is accepted only by its own kind (`swpkg.validate_manifest`: a trainer package never installs or runs on a
detector and vice versa, also when it is validly signed).

```
container (read-only rootfs, uid 10001, init: true)
  python -m launcher [--module trainer]  /app/launcher (image; never updated; writes /data/software/state.json)
    `- child: uvicorn app.server:app      --app-dir /app (built-in) or /data/software/versions/<V<n>> ; 0.0.0.0:8765
         app/software.py  -- request.json -->  launcher   (switch request; the launcher stops/starts the child)
```
- One shared package: `launcher/` at the repository root. Both Dockerfiles take it from the named build context
  `launcher` (`COPY --from=launcher *.py /app/launcher/`; compose `build.additional_contexts: {launcher: ./launcher}`,
  Docker Compose >= 2.17 with BuildKit; by hand `docker build --build-context launcher=./launcher ...`). Without that
  context the build fails (BuildKit would look for an image called `launcher`). Module selection: `python -m launcher
  --module detector|trainer` or env `LAUNCHER_MODULE` (default detector). Overrides: `<P>_PORT`, `<P>_HOST`,
  `<P>_BUILTIN_DIR`, `<P>_STOP_TIMEOUT_S`, `<P>_SWITCH_GRACE_S`, `LAUNCHER_APP`, `LAUNCHER_UVICORN_ARGS`, `LAUNCHER_HEALTH_PATH`.
  Tests: in a checkout `<module>/tests/conftest.py` appends the repo root to `sys.path` (the image has `/app/launcher`).
- Package (schema_version 1), built by `tools/build_package.py --module detector|trainer` (`tools/build_detector_package.py`
  = `--module detector`): zip with exactly `manifest.json`, `signature` and
  files under `app/` and `web/` (path regex `^(app|web)(/[A-Za-z0-9_][A-Za-z0-9._-]{0,99}){1,8}$`; no directory entries,
  symlinks, absolute paths, `..`, duplicates, encryption; <= 5000 files, <= 50 MB uncompressed).
  `manifest.json` = `{schema_version:1, kind:"detector"|"trainer", version:"V<n>", requires_base, created, notes, files:{"app/server.py":"<sha256>", ...}}`
  (every file, exact). `signature` = base64 ed25519 signature over the exact bytes of manifest.json.
  Verification (`launcher/swpkg.py`): signature with `DETECTOR_SOFTWARE_PUBKEY` first (nothing in the manifest is
  trusted before), manifest schema incl. `kind` == this module, file set == manifest set, every SHA-256, `app/server.py` +
  `app/__init__.py` present and its `DETECTOR_VERSION` (parsed, never executed) == manifest version, `requires_base` ==
  the image's base.
- Base id `DETECTOR_BASE` (`launcher/base.py`): `py<python>-ort<onnxruntime>-ul<ultralytics>-<sha256[:10] over Dockerfile,
  requirements.txt, requirements-teach.txt, launcher/*.py, LAUNCHER_API (2)>`, line endings normalised. Computed at image build
  (`/app/launcher/BASE`) and by the package builder from the same files, so it never has to be bumped by hand: any change to
  those files = new base = "needs a new detector installation" for packages built afterwards. (`torch` is unpinned in
  requirements-teach.txt, so two builds of one base can differ in torch; pin it if that matters.)
- Detector volume: `/data/software/state.json` (launcher only: `current`, `previous`, `pending`, `pending_since`,
  `builtin_version`, `last_failure`, `failures[20]`, `history[50]`), `request.json` (app -> launcher), `versions/<V<n>>/{app,
  web, manifest.json, signature}`, staging `versions/.tmp-*`, downloads `downloads/.tmp-*.zip`. Installed versions are kept
  up to `DETECTOR_SOFTWARE_KEEP` (5); older ones are pruned, never the running/current/previous/pending one.
- Switch: `POST /api/detect/system/apply` -> (download, sha256 vs the offer, full verification, extract to staging, verify
  again, rename into place) -> prune -> write `request.json` -> 202. The launcher (polls every 1 s) re-verifies the target,
  stops the child (SIGTERM; SIGKILL after `DETECTOR_STOP_TIMEOUT_S`), sets `pending`, starts the target and watches it:
  healthy (`/api/detect/health` 200) and still healthy `DETECTOR_SWITCH_GRACE_S` (10 s) later -> commit (`previous =
  current`, `current = pending`, `last_failure` cleared); exits or not healthy within `DETECTOR_SWITCH_TIMEOUT_S` (60 s) ->
  kill, `last_failure = {version, reason, time, rolled_back_to}`, start `current` again. The page polls health + system
  and reloads (new web files).
- Fallbacks: crash loop of the committed version (3 exits within 120 s) -> built-in; an installed version that fails
  re-verification at start (tampered volume, other base) -> built-in; container restarted during a trial -> the trial
  counts as failed; a new image (built-in version changed) starts on its built-in version. Without a public key the launcher
  only runs the built-in version.
- The child gets `--app-dir <version root>`, cwd = version root (teaching subprocesses `python -m app.teach.*` therefore run
  the same version; the trainer's job workers `python -m app.worker` likewise), `DETECTOR_WEB=<root>/web`, `PYTHONPATH=/app`
  (the directory holding the launcher package, for `import launcher`), `PYTHONDONTWRITEBYTECODE=1` (no
  `.pyc` next to verified code; a `__pycache__` would fail re-verification). Everything written goes to `/data` or `/tmp`.
- **Data compatibility**: versions share `/data`. A version must keep the data readable for older versions (additive
  changes only) so that "go back" is always safe; otherwise it is not a code-only release.
- Company tooling: `tools/gen_signing_key.py` (once; private key file 0600, prints the public key; one key pair for both
  modules), `tools/build_package.py --module detector|trainer` (+ the wrapper `build_detector_package.py`),
  `tools/publish_package.py` (module from the zip's manifest; `--module ... --list / --unpublish`; + the wrapper
  `publish_detector.py`). The private key stays with a person; the update server never sees it (it optionally verifies
  with the public key, `UPDATE_SOFTWARE_PUBKEY`).
- Update server storage: `software/<kind>/<V<n>>/`. The detector-only layout of before (`software/<V<n>>/`) is moved to
  `software/detector/` at startup (`SoftwareStore.migrate`; the test VM had nothing published).
- **Version names** (owner decision): a software version (detector and trainer alike) is named after the git branch it is
  released from; a release of branch `V<n>` = detector `V<n>` + trainer `V<n>`, built and published separately:
  `V` + 1..9999 without leading zeros, uppercase `V` (`^V([1-9][0-9]{0,3})$`): `V1`, `V2`, ... `V10`; ordered by the number
  (`V10` > `V9`). No other format is a version anywhere (swpkg, the app, the System updates UI, the update server); the
  next release is branch `V<n+1>` with `DETECTOR_VERSION = TRAINER_VERSION = "V<n+1>"`. `build_package.py` refuses to build on a
  `V<n>` branch whose name differs from the module's version constant (`--allow-branch-mismatch` overrides) and only warns on other
  branches / without git. Names in other formats (e.g. legacy `1.2.1` directories or state entries from before the
  rename) are ignored: never listed, offered, run or pruned; a `current`/`previous`/`pending` with such a name falls back
  to the built-in version / null. Model releases (key + release number) and the update server's own version are unchanged.

## Not yet (planned, not designed against)
- Signed model packages (TODO markers in `detector/app/install_model.py`, `update-server/app/package.py`).
- HTTPS deployment of the update server; per-customer licensing; collecting hard cases from customers.
- Consent / privacy notice before a customer sends a taught object (TODO in the detector's Send step).
- Licensing: the customer detector image now contains Ultralytics (AGPL-3.0) + PyTorch for SAM2 teaching - review before
  distributing it to customers.
- Customer builds can then set `DETECTOR_ALLOW_IMPORT=0` (updates are the official path).

## Compose
`compose.yaml`: `detector` (always) and the `company` profile (`trainer`, `update-server`). Volumes `detector-data`,
`trainer-data`, `update-data` (never shared). Every service: read-only rootfs, tmpfs, `cap_drop: ALL`, no-new-privileges,
non-root, memory limits (detector 4g because of SAM2 teaching, trainer 4g, update server 256m), healthcheck, published on 127.0.0.1 only (`DETECT_PORT`, `TRAIN_PORT`,
`UPDATE_PORT`). Detector and trainer: `init: true` (tini), entry point the shared launcher, build context `launcher` (see
"Software updates"); trainer `stop_grace_period: 40s`, detector 15s. The trainer gets `UPDATE_SERVER_URL=http://update-server:8900` + `UPDATE_PUBLISH_KEY`; the detector gets
`UPDATE_SERVER_URL` / `UPDATE_CLIENT_KEY` from `.env` (empty = updates off). `up.ps1 -Company` / `up.sh company` generate
`UPDATE_PUBLISH_KEY`, `UPDATE_CLIENT_KEY` and `UPDATE_CLIENT_KEYS=company-test:<that key>` once (kept afterwards) and point the
test detector at `http://update-server:8900`. Detector and trainer run fine when the update server is down or absent.
`down.ps1` / `down.sh` stop all profiles (volumes kept).
