# yolo-cam

Browser webcam -> YOLO26 object detection (CPU, ONNX Runtime) with boxes + names drawn on an overlay canvas.

## Modules
Three independent modules, each with its own API, image and data volume. Trainer and detector have **no runtime connection**. The contracts are an exported **model package** (zip: `model.onnx` + `manifest.json`) and a customer **submission** (zip: a taught object's labelled frames). The update server carries both: customers send taught objects to the company, the company publishes models back (detectors only make outgoing requests). Details: [docs/architecture.md](docs/architecture.md).

| Module | What | UI | API | Port (127.0.0.1 only) |
|---|---|---|---|---|
| **detector** (`detector/`) | onnxruntime CPU inference, COCO Fast/Accurate + installed custom models; **Teach a new object** (record, outline with SAM2, review, send to the company); **System updates** (its own software version: update / go back). The only thing customers receive. | `/detect/` (tabs Detect / Teach a new object / System updates) | `/api/detect/{ws,models,info,health,updates,system}`, `/api/detect/teach/*` (+ temporary `models/import`, `DELETE models/{id}`) | `DETECT_PORT` |
| **trainer** (`trainer/`) | imports customer submissions from the update server, augmentation + dataset build, trains YOLO26-seg on CPU (started by hand), **export** / **publish** model packages; admin views of published releases and customers. No camera. Company only. | `/train/` (Objects / Train / Results) | `/api/train/*` | `TRAIN_PORT` |
| **update server** (`update-server/`) | stores published model releases per model key and signed detector software versions, answers detector check-ins ("anything new for me?"), serves packages; receives customer submissions (taught objects) for the trainer. Company only; later on the internet behind HTTPS. | none (API only) | `/api/updates/*` | `UPDATE_PORT` |

Flow: **detector** Teach (Objects -> Record -> Select -> Outline -> Review -> Send) -> **update server** stores the submission -> **trainer** imports it (every 60 s or "Check for new objects") -> Train (manual) -> Publish -> **detector** "Update available" -> Update now.

## Run / stop
- Customer (detector only): Windows `.\up.ps1`, Linux `./up.sh` -> prints `http://localhost:<DETECT_PORT>/detect/`.
- Company (trainer + update server + a test detector): `.\up.ps1 -Company` / `./up.sh company`. On first run this generates the update keys into `.env` (`UPDATE_PUBLISH_KEY`, `UPDATE_CLIENT_KEY`, `UPDATE_CLIENT_KEYS=company-test:<key>`) and points the test detector at `http://update-server:8900`; later runs keep them.
- Stop: `.\down.ps1` / `./down.sh` (stops all profiles; volumes `detector-data` / `trainer-data` / `update-data` are kept).
- The scripts pick random free ports and write them to `.env` (other `.env` settings are kept). Plain compose: `docker compose up -d --build` (detector, port 18081) or `docker compose --profile company up -d --build` (also trainer 18082, update server 18083). All settings: [.env.example](.env.example).

## Teach a new object (detector) -> company
1. Detect page, tab **Teach a new object** (only when the detector has `UPDATE_SERVER_URL` + `UPDATE_CLIENT_KEY`; otherwise the tab explains why it is unavailable). Opening it stops live detection: only one camera stream at a time.
2. Objects (name, max 5 in progress) -> **Record** (30 s, session 1 = training; session 2 = validation on a different background, recommended) -> **Select** (blur/duplicate filter) -> **Outline** (click the object, right-click/Shift+click = background; SAM2 propagates through all frames) -> **Review** (accept/reject, ranges, flags, extra outline) -> **Send**.
3. Send builds a submission zip (accepted / usable labels only) and uploads it with the detector's client key (`POST /api/updates/submissions`). Only after the update server's receipt matches (submission id + SHA-256) are the object's frames, labels, thumbnails and jobs deleted locally; the object is listed under "Sent to the company". A failed send keeps everything.
4. SAM2 (PyTorch + Ultralytics) runs only in separate teaching subprocesses, never in the detection process (which stays onnxruntime-only). Outlining is CPU-heavy; the UI says so. The detector's memory limit is 4g because of it (`DETECTOR_TEACH=0` switches teaching off).
5. The trainer imports new submissions every `SUBMISSIONS_POLL_S` (60 s) or on **Check for new objects**, converts them into its object store and then **deletes them on the update server**. Training is always started by hand.
- No consent/privacy notice yet (TODO before customer rollout).

## Model updates (publish -> "Update available" -> "Update now")
1. Trainer, Results: **Publish** on a model. Pick the **model key** (the model line, default = slug of the name, e.g. `pen-mouse`; publish a retrained model under the same key and it becomes the next release), optional notes and customers (empty = all; prefilled with the customers whose submissions are in the model's dataset, still editable).
2. Each detector with `UPDATE_SERVER_URL` + `UPDATE_CLIENT_KEY` checks the update server at startup and every `check_interval_s` (default 6 h). New models / newer releases appear as a banner in the Detect UI.
3. The customer presses **Update now**: the detector downloads the package, verifies its checksum, installs it with the normal validated installer and only then removes the older release of that key. **Versions** lets the customer switch to any other published release (older = rollback); this needs the update server to be reachable.
- Updates are optional and never automatic. Manually imported models are never touched. Detectors only make outgoing requests; trainer and detector never talk to each other.
- Trainer, Results also shows **Published** (unpublish) and **Customers** (last check-in, detector version, installed releases).
- Customer detector: set `UPDATE_SERVER_URL` (the company's HTTPS URL, later) and the customer's `UPDATE_CLIENT_KEY` in `.env`; add `customer:key` to `UPDATE_CLIENT_KEYS` on the update server.
- First build downloads torch/ultralytics (export stage, and since teaching moved to the detector also the runtime image for SAM2) plus the SAM2 weights, and takes a while.

## Detector software updates ("System updates" tab)
The detector can update its own code (Python `app/` + UI `web/`) from the update server and go back to any older version,
without a new image and without Docker socket access. Model updates stay on the Detect page.
- Tab **System updates** (`/detect/#updates`): the running version (big), "Running: built-in / installed from the update
  server", an **Update available -> Update now** banner when a newer compatible version is published, and a dropdown of
  **all** versions (newest, built-in, older; incompatible ones disabled with the reason) with **Install / Revert to selected
  version**. A confirm dialog explains that the detector restarts (a few seconds; detection and teaching are interrupted);
  the page waits and reloads itself. Switching is refused while a teaching job runs. "Built-in" (the version that came
  with the installation) is always available, also without the update server.
- How: the container runs a small **launcher** (`launcher/` at the repo root, shared with the trainer, part of the image,
  never updated) that starts the
  detector as a child process. A switch downloads the version into the detector's volume (`/data/software/versions/`),
  verifies it, and the launcher restarts the child on it. If the new version does not answer `/api/detect/health` within
  `DETECTOR_SWITCH_TIMEOUT_S` (60 s) or exits, the launcher **goes back to the previous version by itself** and the page
  says "Version X could not start and was rolled back (reason)". A version that keeps crashing (3 times in 2 minutes)
  falls back to the built-in version.
- **Signed**: packages are signed by the company (ed25519). The detector verifies the signature and every file hash before
  installing and again before every start. Detectors need the public key in `DETECTOR_SOFTWARE_PUBKEY`; without it the tab
  only shows the version and explains why updates are off.
- A package carries **only code** (`app/`, `web/`). New/changed Python libraries, system packages, onnxruntime/torch/SAM,
  model weights or launcher changes still need a **new detector image**. Each image has a base id (`DETECTOR_BASE`, derived
  automatically from the Dockerfile, requirements files and launcher, see `launcher/base.py`); a package made for
  another base is listed as "needs a new detector installation". A new image starts on its own built-in version.
- **Data compatibility rule**: all versions share `/data` (models, teaching data). A new version must not change data in a
  way an older version cannot read (add fields, never rename/remove them; new files only), otherwise "go back" breaks.
- **Version names = branch names**: each software version is named after the git branch it is released from:
  `V1`, `V2`, `V3` ... (`V` + 1..9999, no leading zeros, uppercase `V`; ordered by the number, so `V10` is newer than
  `V9`). Nothing else (e.g. `1.2.0`) is accepted as a version anywhere. The current code is branch `V1` = detector `V1`
  and trainer `V1`.

## Trainer software updates ("System updates" tab of the trainer)
The trainer updates its own code the same way (same launcher, same signed packages, same rules): the trainer page has two
tabs, **Train** (Objects / Train / Results, unchanged) and **System updates** (`/train/#updates`) with the running version,
**Update available -> Update now**, the dropdown of all versions (newer, older, built-in, "failed to start here"), confirm
dialog, spinner while switching, reload when the trainer is back, rollback message after an automatic fallback.
- Trainer versions are **company-internal**: the trainer lists and downloads them from the update server with its
  publisher key (`UPDATE_PUBLISH_KEY`, which it already has). Customers' client keys never see or download them, and
  detector update checks only ever list detector versions.
- **Switching is blocked while a trainer job runs** (dataset build, training, benchmark): the tab says so and the API
  answers 409; a version switch never kills a training. While a switch is prepared or running no job can start.
- Env (trainer): `TRAINER_SOFTWARE_PUBKEY` (the same company public key as the detectors'; empty = updates off, the tab
  explains why and still shows the version), `TRAINER_SWITCH_TIMEOUT_S` (60), `TRAINER_SOFTWARE_CHECK_S` (3600; 0 = only
  the "Check for updates" button). Base id `TRAINER_BASE` = `py<python>-ul<ultralytics>-<hash of trainer/Dockerfile +
  launcher>` (the trainer pins its libraries in its Dockerfile).
- `docker stop` / a restart while a job runs: the trainer stops the job's worker processes and records the job as
  **interrupted** (resumable from its last checkpoint, as before after a restart).

### Releasing a version (company): detector and trainer
The version is the branch name: release `V<n+1>` from a new branch `V<n+1>` (made from the last release branch or from
the branch with the finished work). A release of branch `V<n+1>` is **detector `V<n+1>` and trainer `V<n+1>`**, built and
published separately (publish only the module(s) that changed, the other one simply has no newer package).

1. Once, by the person who owns releases: `python tools/gen_signing_key.py` (needs `pip install cryptography==44.0.0`).
   It writes the **private key** to `~/.yolo-cam/detector-signing.key` (mode 0600; set `SIGNING_KEY_PASSPHRASE` to encrypt
   it) and prints the **public key**. One key pair signs detector and trainer packages. Keep the private key (and a backup)
   with that person: never in the repo, on the update server or in the trainer. Put the public key into every detector's
   `.env` as `DETECTOR_SOFTWARE_PUBKEY`, into the company `.env` as `TRAINER_SOFTWARE_PUBKEY` (and optionally the update
   server's `UPDATE_SOFTWARE_PUBKEY`, which then refuses badly signed uploads). `up.ps1` / `up.sh` never create keys.
2. Create the release branch and set the same name in the code, e.g. for the release after `V1`:
   `git checkout -b V2`, set `DETECTOR_VERSION = "V2"` in `detector/app/__init__.py` and `TRAINER_VERSION = "V2"` in
   `trainer/app/__init__.py`, commit. Every published version needs a new branch / name; a published name is never reused
   for other code.
3. On that branch, per module: `python tools/build_package.py --module detector --key ~/.yolo-cam/detector-signing.key --notes "What changed"`
   -> `dist/yolo-cam-detector-V2.zip`, and `python tools/build_package.py --module trainer --key ... ` -> `dist/yolo-cam-trainer-V2.zip`
   (only `<module>/app` + `<module>/web`, signed, self-checked; prints version, base, sha256). The tool refuses to build
   when the checked-out branch is a `V<n>` branch with another name than the version constant (`--allow-branch-mismatch`
   overrides) and only warns on other branches (main, feature branches, a copy without git).
   `tools/build_detector_package.py` still works (= `--module detector`).
4. `UPDATE_PUBLISH_KEY=<publisher key> python tools/publish_package.py --server http://localhost:<UPDATE_PORT> dist/yolo-cam-<module>-<version>.zip [--customers a,b]`
   (the module comes from the package; customers only for detector versions, empty = all). `--module detector|trainer --list`
   shows published versions, `--module ... --unpublish <version>` removes one (installed copies stay).
   `tools/publish_detector.py` still works (detector).
5. Detectors see a detector version at their next check (or "Check for updates") in **System updates**; the trainer sees a
   trainer version in its own **System updates** tab.
- Changed a requirements file, a Dockerfile or `launcher/`? That is a new base (for the detector, the trainer or both):
  build and ship a new image; packages built afterwards are only offered as installable to installations running it.

## Detector
- python:3.11-slim + onnxruntime/numpy/opencv-headless + FastAPI/uvicorn (no torch). Loads `fast.onnx` (yolo26n-seg) and `accurate.onnx` (yolo26s-seg), exported to ONNX (640, NMS-free end-to-end head) in a throwaway build stage. Raw [4+nc,anchors] output is also supported (decode + NMS).
- Protocol (`/api/detect/ws`): client sends JSON `{"type":"config","model":"fast|accurate|custom|custom:<id>","conf":0.35,"exclude":[0]}` and binary JPEG frames, one at a time (next frame after each reply). Reply `{w,h,ms,model,dets:[{x1,y1,x2,y2,conf,cls,name,poly}]}` in original pixels; custom models add `model:"custom", model_id, classes`. `exclude` (COCO ids) applies to COCO models only. `custom` = newest installed custom model. Optional `"slider"` (the Conf slider value when `conf` was lowered by the stabiliser; used to scale per-object thresholds the same way, see below). Optional `"class_conf": {class name: threshold}` (custom models): the user's manual per-object values, clamped 0.05..0.95 and scaled by `conf/slider` like the others; unknown names / non-numbers ignored.
- `GET /api/detect/models` lists COCO Fast/Accurate and every installed custom model (id `custom:<id>`, name, version, classes, imgsz, installed, thresholds); the Detect UI model selector is built from it (polled every 10 s).
- **Per-object thresholds** (models from a V5+ trainer): the package's manifest carries a confidence threshold per object (`thresholds`), measured on the validation images after training. The detector uses them automatically: object c is shown when its score >= `t_c + (Conf - 0.35)` (clamped 0.05..0.95), so at the default Conf the computed values apply and the slider shifts all objects together. Settings → **Per object** shows one slider per object of the selected custom model at its automatic value; moving one sets it manually (not shifted by Conf any more; "auto" / "Reset all to automatic" go back). Manual values are remembered in the browser per model line (update key, else model name), so they survive model updates. COCO models: Conf only; older custom models: per-object sliders start at the Conf value. Older detectors (V1-V4) install these packages unchanged and ignore the thresholds. Details: [docs/architecture.md](docs/architecture.md#model-package-schema_version-1).
- Custom models live in the detector's own volume (`DETECTOR_DATA`, default `/data`): `/data/models/<id>/{model.onnx,manifest.json,install.json}`. Several can be installed; each connection picks one.
- Installing a model package:
  - Support CLI (always available): `docker exec -i yolo-cam-detector python -m app.install_model - < package.zip` (also `--list`, `--remove <id>`, `--replace`).
  - **Temporary** Detect UI button "Import model" / `POST /api/detect/models/import` (raw zip body or multipart field `file`, max 200 MB) and a "Remove" control / `DELETE /api/detect/models/{id}` (built-in COCO models cannot be removed). Same validation + atomic install code as the CLI. Controlled by env **`DETECTOR_ALLOW_IMPORT`** (default `1`; `0` -> both endpoints return 403 and the UI hides the controls). Remote model updates (above) are the official path; customer builds can switch the import off.
  - **There is no authentication yet**: anyone who can reach the detector port can import or remove models. Keep the port published on 127.0.0.1 / trusted networks only.
- Teaching (`detector/app/teach/`, data in `/data/teach/`, API `/api/detect/teach/*`): ported from the trainer. SAM2 (`sam2.1_t.pt`, MobileSAM fallback; weights baked into the image under `/weights`) runs in `python -m app.teach.sam_server` (persistent, released after `SAM_IDLE_S`) and `python -m app.teach.worker` (frame selection / propagation, one job at a time). Every state-changing teach route is same-origin only. Env: `DETECTOR_TEACH`, `TEACH_THREADS`, `SAM_IDLE_S`, `TEACH_MAX_SUBMISSION_MB`.
- Read-only root FS, tmpfs `/tmp`, `cap_drop: ALL`, no-new-privileges, non-root (uid 10001), mem limit 4g (SAM2 for teaching; 2g is enough with `DETECTOR_TEACH=0`), healthcheck on `/api/detect/health`.
- Entry point `python -m launcher` (supervises `uvicorn app.server:app` on 8765; compose `init: true` for signal handling/reaping). Without the launcher (`python -m uvicorn app.server:app ...` as before) everything works except switching software versions.
- Build: the shared `launcher/` package comes in as the named build context `launcher` (compose `additional_contexts`, needs Docker Compose >= 2.17 / BuildKit). By hand: `docker build --build-context launcher=./launcher --target runtime ./detector`.

## Trainer
Three pages, no camera: **Objects** (objects received from customers: customer, name, received date, frame/label counts, thumbnails, delete; "Check for new objects"), **Train** (pick objects, augmentation, dataset build, training; started by hand) and **Results** (models, Export, Publish, Published, Customers). Recording and labelling happen on the customer's detector (above). When an object arrives with a name the trainer already has, it is numbered: pen, pen2, pen3... (that is also its class name in the model). Contract and API: [docs/train-spec.md](docs/train-spec.md); measured CPU speeds: [docs/train-benchmark.md](docs/train-benchmark.md).
- After training the worker computes **per-object confidence thresholds** on the validation images (midpoint of the near-best F1 plateau, capped at 0.60, floor 0.15; default 0.35 with < 8 validation instances) and stores them in the model (meta.json) and in exported packages. Results page: table "Detection thresholds" (threshold, precision, recall, validation instances, status) with a note when validation came from frames of the training recording (no separate validation video). Failure never fails the training: the model then has no thresholds (`threshold_info.error`).
- **Held-out test set** (V6, default on, Train > Advanced "Held-out test set"): each object keeps real frames that are never used for training, epoch selection or thresholds - a whole extra recording when the object has 3+ sessions, else a time block of the training clip with gap frames around it (none if too few frames). After training the final model is checked once on them at each object's threshold; Results shows "Test (held-out frames)" (found / missed / false, precision, recall) and warns when test recall is much worse than validation. Not part of exported packages. Details: [docs/train-spec.md](docs/train-spec.md#v6-held-out-test-set).
- Dataset build: **realistic pasting** (default on, Train > Advanced "Realistic pasting" + "Shadow probability"): soft feathered edges, partial lighting/colour match of the pasted object to the background around it, and a soft contact shadow (35% of pastes). Labels are unchanged. Turning it off reproduces the previous composites byte for byte.
- **Backgrounds** tab (V6): a library of real, empty everyday photos reviewed by the company. "Fetch photos" (a trainer job, default 1000, max 3000) takes random photos from [Megalith-10m](https://huggingface.co/datasets/madebyollin/megalith-10m) (Flickr photos labelled CC0 / Public Domain Mark; the trainer reads the URL list through the Hugging Face datasets-server API and downloads from Flickr, at most 4 at a time), stores them at <= 640 px and pre-filters them: too small / extreme aspect / near-duplicate are skipped; people (COCO detector, the baked-in yolo26n-seg.pt), black-and-white, screenshot-, drawing- and text-like photos go to **Filtered** (viewable, can still be approved). Everything else is **Pending** until a person approves it (grid, 60 per page: click = approve, x = reject; "Approve/Reject all on this page"). Rejecting deletes the file. Dataset builds use **approved** photos only, for training images only: `library_bg_share` (default 0.5, Train > Advanced "Library backgrounds" / "Library share") of the paste backgrounds and of the background-only images; photos whose detected COCO labels match a class being trained (cup/mug, phone, mouse, bottle, ...) are skipped. With no approved photo the dataset is byte-identical to V5. The photos stay on the trainer (never exported or sent to customers). **Licence:** Megalith-10m relies on the licence label each Flickr uploader chose; labels can be wrong. Get a legal check before selling models trained with these photos.
- The image no longer contains SAM (only the YOLO26 seg weights + fonts).
- Torch threads default to the CPUs the container can really use (`TORCH_THREADS` to use fewer). There is no hard `cpus:` limit in compose any more (it failed on machines with fewer cores); add one in a `compose.override.yaml` if you want to cap CPU time.
- The Ultralytics fonts are baked into the image (training works offline).
- Entry point `python -m launcher --module trainer` (supervises `uvicorn app.main:app` on 8800; compose `init: true`, `stop_grace_period: 40s`). Tabs **Train** / **Backgrounds** / **System updates** (trainer software updates, above). Build with the named context like the detector: `docker build --build-context launcher=./launcher --target runtime ./trainer`.

## Switching built-in models
Change `FAST_WEIGHTS` / `ACCURATE_WEIGHTS` build args in `detector/Dockerfile` (e.g. yolo11n.pt / yolo11s.pt), then rebuild.

## Tests
- Detector: `docker build --build-context launcher=./launcher --target test ./detector` (pytest: inference, server/WS, registry, installer, import, teaching API + send with a fake SAM worker; no torch needed). Locally: `cd detector && python -m pytest tests` with `requirements.txt` + `requirements-dev.txt`.
- Trainer: `docker build --build-context launcher=./launcher --target test ./trainer` (pytest, no torch needed). Locally: `cd trainer && python -m pytest tests` (needs fastapi, httpx, opencv-python-headless, numpy, pyyaml, cryptography).
- The launcher lives at the repo root (`launcher/`, no tests of its own there): in a checkout each module's `tests/conftest.py` appends the repo root to `sys.path` when `<module>/launcher` does not exist; in the images it is `/app/launcher`. Its tests: `detector/tests/test_launcher.py` + `test_swpkg.py` (detector module, full state machine) and `trainer/tests/test_launcher_trainer.py` (trainer module).
- Update server: `docker build --target test ./update-server`. Locally: `cd update-server && python -m pytest tests` with `requirements.txt` + `requirements-dev.txt`.
- JS (node, no npm): `node --test detector/tests/web/tracker.test.js detector/tests/web/detectlib.test.js detector/tests/web/teachlib.test.js detector/tests/web/systemlib.test.js trainer/tests/web/trainlib.test.js trainer/tests/web/systemlib.test.js`.
- Detector tests include the software package format (`test_swpkg.py`), the launcher state machine with a fake child (`test_launcher.py`) and the System updates API (`test_software_api.py`); they need `cryptography` (in `requirements.txt`). Trainer: `test_software_api.py` (incl. the job-running block), `test_launcher_trainer.py`. `detector/web/systemlib.js` and `trainer/web/systemlib.js` must stay identical (`trainer/tests/web/systemlib.test.js` checks it).
- E2E/benchmark: `python tests/e2e.py <DETECT_PORT>` (needs `websockets`).

## Troubleshooting
- Camera blocked: allow it in the browser; use **http://localhost:<port>** (secure context), not a LAN IP.
- "No camera" / "in use": close other apps using the webcam.
- Docker hangs on Windows: use the `fix-docker-service` skill.

## Moving to Linux
Nothing Windows-specific. `docker buildx build --platform linux/amd64 ./detector` if building elsewhere. The camera is captured by the browser, so no /dev/video mapping. For a GPU, swap to onnxruntime-gpu and a CUDA provider (not included).

## Instance segmentation (exact outlines)

The detector uses Ultralytics YOLO26 **segmentation** models (`yolo26n-seg` = Fast, `yolo26s-seg` = Accurate), exported to ONNX at build time (no torch/ultralytics in the runtime image). The overlay outlines each object along its mask boundary instead of a rectangle; the header has an **Outline: Exact / Box** switch.

- Server: mask = sigmoid(coeffs x prototypes), cropped to the detection box, bilinearly upsampled with the letterbox undone, thresholded at 0.5, largest external contour, simplified (<= 120 points). Max 40 detections per frame get a polygon; excluded classes (e.g. persons) are dropped before any mask work.
- Protocol: each detection gains `"poly": [[x,y],...]` in original frame pixels, or `null` (no valid contour / not in top 40 / box-only model). Boxes are still sent; the UI falls back to the rectangle when `poly` is null.
- Tradeoff: seg models are slower than box-only ones (bigger head + mask decoding); expect roughly 1.3-2x the latency on CPU.
- Box-only models: build with `docker compose -p yolo-cam build --build-arg FAST_WEIGHTS=yolo26n.pt --build-arg ACCURATE_WEIGHTS=yolo26s.pt` (or edit the ARG defaults in detector/Dockerfile). Detections then have `"poly": null`.

## Stability (temporal tracker)

Header select **Stability**: Off / Low / Medium (default) / High. Off = raw per-reply drawing. Otherwise `detector/web/tracker.js` (client-side only) smooths the overlay:

- **Hysteresis**: the browser asks the server for a lower confidence (`slider x low-factor`, min 0.05). An object is shown only once its track has enough hits in its last 3 frames (1/2/3 for Low/Medium/High) and smoothed confidence >= slider; it stays shown while smoothed confidence >= slider x 0.75/0.6/0.5. The slider is therefore still the "show" threshold.
- Greedy IoU association, decayed class voting (label switches only if another class leads by 30%), EMA confidence.
- Coasting: a missed object keeps being drawn, fading out, for 250/500/900 ms; re-detection revives it.
- Box and 64-point resampled polygon are smoothed with time-based EMA (tau 50/90/150 ms, faster on large motion) and redrawn every animation frame.
- Model change / camera stop resets tracks. Choice is saved in localStorage.
- Custom models with per-object thresholds or manual per-object values: each track uses its class's effective threshold (manual value, else `t_c + slider - 0.35`) instead of the slider for showing / holding (`classThreshold` option of the tracker).

JS tests (no npm): `docker run --rm -v ${PWD}/detector:/d:ro node:22-alpine node --test /d/tests/web/tracker.test.js /d/tests/web/detectlib.test.js`

## Debug / replay (flicker analysis)
Open `http://localhost:<DETECT_PORT>/detect/?debug=1`: a small overlay shows raw detections, shown tracks and overlay transitions/min, plus a **Record 20s** button that downloads `yolo-cam-rec-*.json` (raw WebSocket replies with timestamps and the slider/model/stability settings). Replay a recording through the tracker offline (metrics: visibility transitions raw vs tracked, track churn, duplicates, label flips, jitter, lag, presence):

```powershell
docker run --rm -v ${PWD}\detector:/d:ro -v <folder-with-recording>:/r:ro node:22-alpine node /d/tools/eval/replay.js /r/yolo-cam-rec-123.json
```
Options: `--stab low|medium|high`, `--thr 0.35,0.5`, `--ex 0|none|both`, `--tracker <path>` to compare another tracker.js. `detector/tools/eval/rec.py` records a video file through the live detector the same way (python + cv2 + websockets; see its header).

## Agent skill
`skills/yolo-cam-train/SKILL.md` is the project skill used while building the Train feature (architecture, file map, rebuild rules, pitfalls). To use it, copy the folder into your agent's skills directory.

## Licensing note
This project's own code is released under the [MIT License](LICENSE).

The detector and trainer images install [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0) and download Ultralytics and SAM2 model weights at build time. Those components keep their own licenses and are not covered by the MIT license above. Review them before redistributing the images.

**Important:** since "Teach a new object" moved into the detector, the **customer** detector runtime image itself now contains Ultralytics (AGPL-3.0) and PyTorch (used only by the teaching subprocesses). The licensing of distributing that image to customers must be reviewed before any customer rollout (options: an Ultralytics enterprise license, or replacing the Ultralytics SAM wrapper with Meta's own `sam2` package).

