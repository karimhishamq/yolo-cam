---
name: yolo-cam-train
description: Work on the yolo-cam "teach the app new objects" feature - the trainer container (FastAPI job framework, YOLO26-seg CPU training, ONNX export, model registry, SAM2 labelling in later phases). Use when editing C:\Users\moata\yolo-cam\trainer, docs/train-spec.md, the Train tab, or the detector custom-model integration.
---
# yolo-cam trainer (phases 1-3 done)
Contract: `C:\Users\moata\yolo-cam\docs\train-spec.md` (APIs, /data layout, detector + UI contract; marks P1/P2/P3). Numbers: `docs/train-benchmark.md`.

## Architecture
- Compose project `yolo-cam`, three independent modules (docs/architecture.md): **detector** (always; FastAPI/uvicorn + onnxruntime, own volume `detector-data`, UI `/detect/`, 127.0.0.1:${DETECT_PORT}) and, in profile `company`, **trainer** (4 GB, no hard CPU limit, own volume `trainer-data`, UI `/train/`, 127.0.0.1:${TRAIN_PORT}). No shared volume, no runtime link: trainer exports a model package (`GET /api/train/models/{id}/export`), the detector installs it (`python -m app.install_model` or its temporary Import button, flag DETECTOR_ALLOW_IMPORT). Also in profile `company`: **update-server** (API only, 256 MB, volume `update-data`, 127.0.0.1:${UPDATE_PORT}): trainer Publish -> update server (UPDATE_PUBLISH_KEY) <- detectors poll it (UPDATE_SERVER_URL + UPDATE_CLIENT_KEY; empty URL = off). Model identity across retraining = model **key** + per-key **release** number (install.json of update-installed models).
- `trainer/app/main.py` = light FastAPI (NO torch/ultralytics imports, a test enforces it). Heavy jobs = subprocess `python -m app.worker <kind> <job_dir>` in its own process group; events as lines `@@EV {json}` on stdout; `jobs.py` applies them via `progress.Tracker`, persists `/data/jobs/<id>/state.json`, one job at a time, restart => `interrupted`, train resumes from last.pt.
- New heavy job type: add `run_<kind>` in worker.py + dispatch in `main()`, emit `state/phase/bench_progress/done/error` events, add an endpoint that calls `jm.start(kind, params)`.

## File map (trainer/)
Dockerfile (stages: base -> test (pytest) -> runtime; weights + Ultralytics fonts baked in), app/{main,jobs,progress,worker,registry,export,publish,dataset,estimate,resources,config,util}.py (publish.py = update server client; util.same_origin + the cross-site middleware in main.py), web/ (Train UI; Results step has Publish / Published / Customers), tests/ (fake_worker.py stands in for the worker; test_publish.py fakes the update server with httpx.MockTransport), tools/{make_pseudo_dataset,bench_sam}.py.

## File map (update-server/, detector update client)
- update-server/: Dockerfile (base -> test -> runtime), app/{server,store,package}.py, tests/test_server.py. Files only (no DB): `/data/releases/<key>/<n>/{package.zip,release.json}`, `/data/clients/<customer>.json`.
- detector/app/updates.py (Updater: check loop, apply = download -> sha256 -> install_model.install(source="update", extra={key,release,...}) -> remove other installs of the key), endpoints `/api/detect/updates[/check|/{key}/apply]` in server.py, UI banner + Versions panel in web/app.js (helpers in detectlib.js), tests/test_updates.py (fake server via httpx.MockTransport).

## Run tests / rebuild safely
- Tests: `docker build --target test -t yolo-cam-trainer-test:tmp C:\Users\moata\yolo-cam\trainer` (runs pytest at build), then `docker rmi yolo-cam-trainer-test:tmp`. Faster loop: mount the source into a built base image and run `python -m pytest -q tests`.
- Deploy: `cd <repo>; docker compose --profile company up -d --build [trainer]` (keeps ports from .env). **Never run up.ps1 in dev, never docker prune**, touch only yolo-cam* resources. Long builds (first trainer build is several GB/10+ min): bash run_in_background + poll task_output.
- Other suites: `node --test detector/tests/web/*.test.js trainer/tests/web/trainlib.test.js` (pass FILES); detector: `docker build --target test` in detector/; update server: `docker build --target test ./update-server`.
- Recreating the trainer container kills a running job (it becomes `interrupted`; resume works).

## Conventions
JSON errors `{"error":...}`; atomic JSON writes (util.write_json_atomic); ids `[A-Za-z0-9._-]`; models only contain the user's classes; export always `format=onnx, imgsz=<train imgsz>, nms=False, simplify=True`.

## Pitfalls learned
- read_only rootfs: ultralytics needs writable settings dir => YOLO_CONFIG_DIR=/tmp/Ultralytics (tmpfs); plots=False avoids font download; weights are loaded by absolute path from /weights (no network at runtime); only /data and /tmp are writable. Named volume gets uid 10001 from the image's /data.
- Ultralytics 8.4: `trainer.tloss` is a dict (not tensor); loss keys include l1, sem; final validation re-fires on_fit_epoch_end (epoch > epochs) - ignore it.
- tqdm bars and event lines share one pipe: emit with leading newline and parse `@@EV` anywhere in the line; drop bars from log tail.
- Exported ONNX input size = training imgsz (not 640): detector must read it from the model.
- docker cp into the read_only container only works for volumes (/data), not rootfs.
- Windows PowerShell 5.1: no && ||; quote carefully; multi-line python -c strings break - write a script file and docker cp it.
- SAM2VideoPredictor: imgsz 512 is ~4.5x faster than 1024 (0.87 vs 4.1 s/frame on this CPU).
- Web UIs are baked into their module images: trainer/web -> trainer image, detector/web -> detector image. Rebuild that service after every JS/CSS change. The Train UI has its own camera (train-camera.js) and toast; there is no window.YC bridge any more.
- Detector style.css has a global `canvas{position:absolute;...}` rule (the Train UI's base.css does not). Native `el.append(null)` prints "null": use TrainUI.put / h().
- Detector is FastAPI now (`app.server:app`); its WS is `/api/detect/ws`, frames capped by `--ws-max-size 8388608`.
- (P3) E2E harness: C:\Users\moata\.minimax\scratchpads\yolo-cam-verify\{cdp_h.py,p3_s*.py} (headless Chrome :9556, fake camera from p3_frames via p3_srv.py :9777, venv python). `Runtime.evaluate` of a DOM element returns {} (falsy): wrap in !!(). Page.addScriptToEvaluateOnNewDocument is per-CDP-session: re-register in every script. Do not pipe long-running python through Out-String in a bash call (no live output) - run it with Start-Process -RedirectStandardOutput.
- (P3) Benchmark.json: a UI benchmark overwrites it; back it up with docker cp from /data first and restore after tests.
