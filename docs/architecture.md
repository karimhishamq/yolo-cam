# yolo-cam architecture

Two independent modules. Each has its own frontend, API, Docker image and data volume, and each runs without the other.
There is **no runtime connection** between them: no shared volume, no HTTP calls. The only contract is the
**model package** the trainer exports and a detector installs.

```
 company                                                customer
 +-------------------------+   model package (.zip)    +-------------------------+
 | trainer  /train/        | ------------------------> | detector  /detect/      |
 |  /api/train/*           |   (download, then import  |  /api/detect/*          |
 |  volume trainer-data    |    via UI or support CLI) |  volume detector-data   |
 +-------------------------+                           +-------------------------+
         (company also runs a detector next to the trainer for testing)
```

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

- Custom model registry (own volume, `DETECTOR_DATA`, default `/data`): `models/<id>/{model.onnx, manifest.json, install.json}`.
  Installs are staged in `models/.tmp-*` and renamed into place (atomic); the server reads the directory on demand, so
  installs/removals apply without a restart. Loaded sessions are cached (LRU, `CUSTOM_MODEL_CACHE`, default 3); input size
  comes from the ONNX input shape; class names from the manifest (checked against the ONNX metadata at install time).
- Install paths (one code path, `app.install_model.install`):
  - support CLI, always available: `docker exec -i yolo-cam-detector python -m app.install_model - < pkg.zip` (`--list`, `--remove ID`, `--replace`);
  - temporary UI button / import endpoint while `DETECTOR_ALLOW_IMPORT=1` (default). Set `0` to switch both off (403, controls hidden).
- **No authentication yet.** Whoever reaches the detector port can import/remove models. Publish on 127.0.0.1 or trusted networks only.
- Env: `DETECTOR_DATA`, `FAST_MODEL`, `ACCURATE_MODEL`, `DETECTOR_THREADS` (default: CPU count), `CUSTOM_MODEL_CACHE`,
  `DETECTOR_ALLOW_IMPORT` (default 1), `DETECTOR_MAX_IMPORT_MB` (default 200).

## Trainer (`trainer/`, company only)
- FastAPI, port 8800; heavy work in subprocesses (see [train-spec.md](train-spec.md)). UI: `web/` at `/train/` (`/` redirects), own camera handling and toast.
- Models: `/data/models/<id>/{model.onnx, best.pt, meta.json}` in its own volume. `GET/DELETE /api/train/models[/{id}]`,
  **`GET /api/train/models/{id}/export`** -> the package (download; `X-Model-Sha256` header). Nothing is "activated" anywhere.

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
- Same `id` = same model; reinstalling needs `--replace` (`?replace=true`). A retrained model gets a new id.

## Not yet (planned, not designed against)
- Remote update service ("update available -> Update now" for models and detector software): calls the same `install()`;
  then `DETECTOR_ALLOW_IMPORT=0` for customers. TODO marker in `app/install_model.py`.
- Signed packages: verify in `validate_package()` before extraction (TODO marker there).
- Collecting hard cases from customers.

## Compose
`compose.yaml`: `detector` (always) and the `company` profile (`trainer`). Volumes `detector-data`,
`trainer-data` (never shared). Every service: read-only rootfs, tmpfs, `cap_drop: ALL`, no-new-privileges, non-root,
memory limits, published on 127.0.0.1 only. `up.ps1 [-Company]` / `up.sh [company]`, `down.ps1` / `down.sh`.
