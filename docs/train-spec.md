# yolo-cam "Teach new objects" - shared contract (train-spec)

Single source of truth for phases 2/3. **P1** = implemented and tested in phase 1 (`trainer/`). **P2** = data pipeline (implemented, phase 2), **P3** = web UI + detector integration (implemented, phase 3; see section 9).
Everything lives in the `trainer` container (FastAPI, port 8800, published on 127.0.0.1:`TRAIN_PORT`; UI at `/train/`). Local only, no cloud.
**Section 10 (module split) supersedes everything about the detector link, `active.json` and activation below.**
**Section 11 (teaching moved to the detector) supersedes sections 4.1-4.2, 6 steps 1-4 and the recording/labelling parts of 8 and 9:** recording, frame selection, SAM2 outlining and review now run in the **detector** (`detector/app/teach/`, API prefix `/api/detect/teach`, data `/data/teach/`). The trainer receives the results as customer submissions through the update server.

## 1. Rules
- API process stays light: **never import torch/ultralytics in `app/main.py` or modules it imports**. Heavy work = subprocess (`python -m app.worker <kind> <job_dir>`), own process group, cancel = kill group. Add new worker kinds in `app/worker.py` (kind name == job `type`).
- One heavy job at a time (409 + `active_job` otherwise). Torch threads = CPUs available to the container (affinity / cgroup quota); env `TORCH_THREADS` lowers it. Trainer container: 4 GB RAM, no hard CPU limit.
- All JSON errors: `{"error": "text", ...extra}` with HTTP 4xx. Ids match `[A-Za-z0-9._-]{1,80}`. Writes of shared files are atomic (tmp+rename, `util.write_json_atomic`).
- Models are trained for ONLY the user's classes. Class index = position in `classes` (data.yaml `names`).

## 2. Volume layout (`trainer-data` -> `/data`; trainer only)
| Path | Content |
|---|---|
| `objects/<oid>/object.json` | {id, name, class_index?, created} |
| `objects/<oid>/sessions/<sid>/session.json` | {id, role: train\|val, state: recording\|finished, started, frames, fps_hint, notes} |
| `.../<sid>/raw/<fid>.jpg` | uploaded frames (fid = zero-padded seq, e.g. 000123) + `raw/index.json` [{fid, t_client_ms}] |
| `.../<sid>/selected/<fid>.jpg` | frames kept by selection job (+ `selected/index.json` with sharpness/diversity scores) |
| `.../<sid>/labels/<fid>.json` | {fid, polygon:[[x,y]...] (px of the jpg), bbox, area, status: auto\|accepted\|rejected, flags:[..], seed:bool} + `labels/masks/<fid>.png` (optional) |
| `.../<sid>/thumbs/<fid>.jpg` | 160 px thumbnails |
| `datasets/<did>/` | `data.yaml`, `images/{train,val}/*.jpg`, `labels/{train,val}/*.txt`, `build.json` (settings, counts, warnings) - layout in section 3 |
| `models/<mid>/` | `model.onnx`, `best.pt`, `meta.json` (best.pt never leaves the trainer; export = section 10) |
| `jobs/<jid>/` | `state.json`, `params.json`, `log.txt`, `runs/` (ultralytics run dir; `runs/train/weights/last.pt` enables resume) |
| `benchmark.json` | latest benchmark {created, threads, cpus, note, rows:[{imgsz,batch,sec_per_iter,overhead_per_val_img,peak_*_mb,...}]} |

## 3. Dataset layout (validated by P1 `dataset.validate_dataset`, preflight of every training job)
```
datasets/<did>/data.yaml     path: /data/datasets/<did> | train: images/train | val: images/val | names: {0: bottle, 1: cup}
datasets/<did>/images/{train,val}/<name>.jpg     datasets/<did>/labels/{train,val}/<name>.txt
label line:  <cls> x1 y1 x2 y2 x3 y3 ...   (normalized 0..1, >=3 points, area > 0); empty/missing .txt = background-only image
```
Validator errors: missing yaml/dirs, no images, unparsable line, class not in names, <3 points, coords outside 0..1, zero-area polygon, **a class with 0 train or 0 val instances**. Warnings: <20 train instances of a class, orphan labels. Validation set must come from the `val`-role sessions (different backgrounds); fallback: last 20% time-block of train frames (never random split - near-duplicate frames leak) with a warning in `build.json`.

## 4. REST API (prefix `/api/train`)
### 4.1 Objects / sessions / frames (P2) - MOVED to the detector (`/api/detect/teach`, section 11); the trainer keeps only read-only object routes
| Method + path | Request -> Response |
|---|---|
| POST `/objects` | {name} -> 201 {id,name,sessions:[]}; max 5 objects (409) |
| GET `/objects` , GET `/objects/{oid}` | list / detail incl. sessions summary (frame counts, labelled counts) |
| PATCH `/objects/{oid}` {name} , DELETE `/objects/{oid}` | rename / delete all its data (409 if used by running job) |
| POST `/objects/{oid}/sessions` | {role:"train"\|"val"} -> 201 {id,role,state:"recording"} (one train + one val per object) |
| POST `/objects/{oid}/sessions/{sid}/frames` | multipart: `file`=JPEG, `t`=client ms timestamp -> 201 {fid, count}. Client sends ~5 fps for ~30 s (~150 frames), JPEG q~0.85 |
| POST `.../sessions/{sid}/finish` | -> {state:"finished", frames}. 422 if < 30 frames |
| DELETE `.../sessions/{sid}` | wipe session |
| POST `.../sessions/{sid}/select` | {target:60, min_sharpness?} -> job (type `select`): drops blurry frames (variance of Laplacian), picks diverse frames (greedy farthest-point on small image embeddings + temporal spacing), copies to `selected/` |
| GET `.../sessions/{sid}` | status {state, frames, selected, labelled, accepted, rejected} |
| GET `.../sessions/{sid}/frames?set=raw\|selected` , GET `.../frames/{fid}.jpg` , GET `.../thumbs/{fid}.jpg` | listing [{fid,t,sharpness,status,flags}] / image bytes |
### 4.2 Labelling with SAM2 (P2) - MOVED to the detector (section 11)
| Method + path | Request -> Response |
|---|---|
| POST `.../sessions/{sid}/seed` | {frame_id, points:[{x,y,label:1\|0}]} (px in frame; 1-3 points) -> {polygon:[[x,y]..], bbox, area, preview:"data:image/jpeg;base64,..."} (single-image SAM2, interactive, <~2 s) |
| POST `.../sessions/{sid}/propagate` | {seed_frame_id, points, direction:"both"} -> job (type `propagate`); writes `labels/<fid>.json`; progress {done,total} in `progress` |
| GET `.../sessions/{sid}/labels` | [{fid, status, flags:[area_jump,bbox_jump,low_iou,lost,edge_touch,tiny,fragmented], area, bbox, polygon?}] (`?polygons=1` adds polygons) |
| PATCH `.../sessions/{sid}/labels/{fid}` | {status:"accepted"\|"rejected"} (or {polygon} manual edit) -> label |
| POST `.../sessions/{sid}/labels/bulk` | {fids:[..], status} |
Flag semantics: area_jump = area changes >2.5x vs previous frame; bbox_jump = center shift > 0.5 bbox size; low_iou = SAM predicted-IoU < 0.6; lost = empty mask; edge_touch = bbox touches frame border; tiny = area < 0.2% of frame. UI marks flagged frames first in the review grid.
### 4.3 Dataset build (P2)
| POST `/datasets/build` | {object_ids:[..], name?, augmentation:{copy_paste_multiplier:3, background_sources:["frames","generated"], flip:true, hsv:true, scale:[0.6,1.4], rotate:15, bg_only_fraction:0.1, seed?}, imgsz_hint?:480} -> job (type `dataset`) -> result {dataset_id, counts, warnings} |
Uses only `accepted` labels. Copy-paste: cut the polygon from a frame, paste on backgrounds (other sessions' frames with the object masked out, generated gradients/noise), random scale/rotation/flip, HSV jitter; write polygon labels. Background-only images = empty labels. Train images from train-role sessions, val from val-role sessions (+ their un-augmented real frames only).
### 4.4 Training, registry (P1 - implemented)
| Method + path | Notes |
|---|---|
| GET `/health`, GET `/status` | health; {active_job, cpus, free_mem_mb, cgroup_limit_mb, free_disk_mb, threads, benchmark:{measured,created}} |
| GET `/datasets`, GET `/datasets/{did}/validate` | list; validator report {ok, errors[], warnings[], names[], counts{train_images,val_images,*_background,per_class{name:{train,val}}}} |
| GET `/estimate?images=&epochs=&imgsz=&batch=[&val_images=]` | {measured:bool, basis, sec_per_iter, sec_per_epoch, iters_per_epoch, seconds_total, minutes_total, preflight:{ok,errors,warnings,free_mem_mb,est_need_mb}} - **always show `measured`** (false = conservative default) |
| POST `/benchmark` | {imgsz_list:[640,480,416], batch:[4,8], images:32} -> 201 job (type `benchmark`); result in `/data/benchmark.json` (~1.5 min per combination) |
| POST `/jobs` | {type:"train", dataset_id, name, imgsz:480, epochs:60, batch:8, freeze:10, patience:15, time_hours?:null, workers:2, base:"yolo26n-seg.pt"\|"yolo26s-seg.pt", force?:false} -> 201 job. 422 {report} invalid dataset/params; 409 {error, preflight} not enough RAM/disk or {active_job} busy |
| GET `/jobs?type=&limit=` , GET `/jobs/{id}` | list summary / full job (poll) |
| GET `/jobs/{id}/events` | SSE: `event: progress` with the **full job JSON** (only when changed, <=1/s, `: keepalive` otherwise), final `event: end` |
| POST `/jobs/{id}/cancel` , POST `/jobs/{id}/resume` | cancel running (kills process group) -> state `cancelled`; resume interrupted/failed/cancelled train job from last.pt (409 if no checkpoint) |
| GET `/models` , GET `/models/{id}` , DELETE `/models/{id}` | {models:[meta], keep}. Newest 5 kept (env KEEP_MODELS) |
| GET `/models/{id}/export` | model package zip (section 10) |
**Per-object confidence thresholds (V5).** After training (best.pt chosen), `app/thresholds.py` runs the model on the
dataset's validation images (`images/val`, conf 0.05, training imgsz), matches predictions to the ground-truth boxes of
the labels per class (greedy by score, IoU >= 0.5 on boxes; another class's prediction never matches), and sweeps
thresholds 0.05..0.95 (step 0.01): precision, recall, F1. Per class (V6): the *near-best plateau* is the contiguous
run of thresholds with F1 >= best F1 - 0.01 that contains a best point (several runs: the widest, then the lower); the
class gets the **midpoint** of that plateau (lower grid point on a half step), **capped at 0.60** (`THRESH_MAX`) and
floored at 0.15. (V5 took the top of the plateau, clamped to 0.90: on a real VM run Pen got 0.78 and Mouse 0.79 - too
strict for a new camera.) A contiguous run rather than every near-best threshold, so the midpoint never falls into a dip
between two separate good regions. < 8 validation instances -> default 0.35 (`status: "not_enough_data"`); never detected
(best F1 = 0) -> 0.35 (`"no_detections"`). meta.json (and the exported manifest) get `thresholds {class: t}` and
`threshold_info {basis, method, default, min_instances, pred_conf, val_images, classes:{class:{threshold, precision,
recall, f1, val_instances, status, basis, plateau: [lo, hi] | null, capped}}}` (precision/recall/F1 at the chosen
threshold; `capped`: the midpoint was above 0.60). `basis`: `"validation_session"` or `"held_out_frames"` (validation came
from time blocks of the training recording: dataset `build.json` `val_basis` per class; older builds are inferred from
`val_policy`/warnings) - the Results page then says the value is an estimate. The ultralytics call is isolated: any
error is recorded as `threshold_info.error`, the job still finishes and the model ships without thresholds.

### 4.5 Job object (all job types)
```json
{"id":"train-20261205-060234-7171","type":"train","state":"training","phase":"training","created":"..Z","started":"..Z","finished":null,
 "params":{...},"error":null,"resumable":false,"model_id":"m20261205-060234-bottle-e2e","result":null,
 "progress":{"epoch":2,"epochs_total":60,"batch":4,"batches_total":13,"done_batches":17,"pct_total":2.18,"it_per_s":0.44,"sec_per_epoch":35.1,
   "elapsed_s":96.4,"eta_s":2050,"loss":{"box":0.69,"seg":0.48,"cls":0.32,"l1":0.005,"sem":0.52},"val_loss":{"box":0.64,"seg":1.1,"cls":0.83},
   "metrics":{"precision_box":0.99,"recall_box":1.0,"mAP50_box":1.0,"mAP50_95_box":0.83,"precision_mask":0.99,"recall_mask":1.0,"mAP50_mask":1.0,"mAP50_95_mask":0.85},
   "best":{"epoch":3,"fitness":1.77},"lr":0.0006,"rss_mb":1646,"cgroup_mb":1591,"peak_rss_mb":1984,"peak_cgroup_mb":1933,
   "time_limit":{"hours":0.5,"remaining_s":1700}|null,"early_stop":{"patience":15,"epochs_without_improvement":0,"stopped":false,"reason":null},
   "train_images":100,"val_images":20,"history":[{"epoch":1,"loss":{..},"val_loss":{..},"metrics":{..},"fitness":1.68}],"bench":[]},
 "log_tail":["last <=50 log lines"]}
```
- States: `queued|preparing|training|exporting|done|failed|cancelled|interrupted`. Non-train jobs reuse them (`training` = running). `interrupted` = trainer restarted mid-job.
- `pct_total` = completed batches / (epochs*batches) of the whole run (validation time not counted; ETA uses EMA of epoch seconds, capped by the time limit). Train = pure CPU, ~0.4-0.5 it/s at imgsz 480 batch 8.
- Other job types (P2) must keep this envelope and use `progress.pct_total`, `progress.phase`, `result`.
- Model `meta.json`: {id, name, classes:["bottle",..], imgsz, created, dataset_id, metrics{...best epoch}, best_epoch, base, train{...}, dataset_counts, seconds, onnx_bytes}. (`active.json` was removed in section 10.)

## 5. Detector integration contract (P3, do not break COCO) - SUPERSEDED by section 10
1. Detector mounts `yolo-data` read-only at `/data`. Poll `/data/models/active.json` mtime every ~2 s (or per connection); on change: load new ONNX in the background, swap atomically, keep serving the old model meanwhile. Missing/invalid file, `id:null`, or load error -> COCO (log it).
2. Class names from ONNX metadata (`session.get_modelmeta().custom_metadata_map["names"]` = python-dict string like `{0: 'bottle'}`; parse with `ast.literal_eval`) - same list as active.json `classes`.
3. **Input size is NOT fixed**: the custom ONNX has a static input = training imgsz (e.g. 480; protos `[1,32,imgsz/4,imgsz/4]`). Read it from `get_inputs()[0].shape` and letterbox to it; `SIZE`/stride in `detector.py` must become per-model (currently the global 640). Output layout is identical to shipped models: `output0 [1,300,38]`, `output1 [1,32,H/4,W/4]` (verified).
4. WS config: `{"type":"config","model":"custom"}` selects it (`fast|accurate` remain COCO). If no custom model is active, answer with the current default and an `info` field. Class filter/exclude use custom indices. Server may send `{"type":"models","custom":{id,name,classes}|null}` on connect and on hot reload.
5. Tracker / colours must not assume 80 classes.

## 6. UI contract - "Train" tab wizard (P3)
| Step | Screen | Calls |
|---|---|---|
| 1 Objects | name up to 5 objects; list with status | POST/GET/DELETE `/objects` |
| 2 Record | per object, "train" then "val" session: ~30 s, ~5 fps JPEG frames from the existing camera, "move/rotate the object, change background" hints; val must use a different background | POST sessions, POST frames (sequential, retry), `/finish` |
| 3 Select | automatic; progress bar | POST `/select`, SSE `/jobs/{id}/events`, GET frames/thumbs |
| 4 Label | click 1-3 points on one frame (green=object, red=background) -> preview; accept -> propagate with progress; review grid (flagged first), reject bad frames, re-seed | POST `/seed`, POST `/propagate`, GET `/labels`, PATCH labels |
| 5 Build | augmentation sliders (defaults from 4.3), shows counts + validator report | POST `/datasets/build`, GET `/datasets/{id}/validate` |
| 6 Train | choose imgsz/epochs; **estimate shown first with measured flag** (and "run benchmark" button); Start; live card: epoch x/y, pct, ETA, sec/epoch, it/s, losses + mAP chart from `history`, RSS, log tail; Cancel; Resume after restart | GET `/estimate`, POST `/jobs`, SSE events, cancel/resume |
| 7 Results | metrics table, Export (package download) / delete old versions | GET `/models`, GET `/models/{id}/export` |

## 7. Files (P1)
`trainer/app/{main,jobs,progress,worker,registry,dataset,estimate,resources,config,util}.py`, `trainer/tests/` (pytest, no torch needed), `trainer/tools/{make_pseudo_dataset,bench_sam}.py`, measurements in `docs/train-benchmark.md`.

## 8. Phase 2 (data pipeline) - as implemented (supersedes sections 4.1-4.3 where different)
> Recording, selection, seed, propagate and label review described here now live in the detector (`detector/app/teach/{store,api,selection,samclient,sam_server,propagate,geom}.py`, same rules, prefix `/api/detect/teach`, module names `app.teach.sam_server` / `app.teach.worker`). The **Build** and **Jobs** parts still apply to the trainer. `trainer/tools/e2e_pipeline.py` was removed.

Code (originally): `trainer/app/{store,pipeline_api,selection,samclient,sam_server,propagate,geom,augment,dsbuild}.py`; now in the trainer: `store, pipeline_api (read-only objects, datasets, storage), geom, augment, dsbuild, submissions`.
- **Ids**: object `<slug>-<4hex>`, session `<role>-<4hex>` (one train + one val per object, 409 otherwise). Names: 1-40 chars letters/digits/space/-_. ; max 5 objects; <=400 frames/session, <=5 MB and 64..4096 px per frame (JPEG magic + decode checked); frame upload accepts 1..50 `file` parts + repeated `t`, atomic per request, response `{fid, fids, count}`.
- `GET /objects` -> `{objects:[...]}`. `POST .../finish` body optional `{auto_select:true, target, target_min:60, target_max:100, blur_rel:0.4, min_sharpness}` -> `{state, frames, job}` (starts the `select` job; if another job is running `job:null` + `select_error`; use `POST .../select` later). `GET .../selection` = manifest (per-frame scores, drop reasons, counts captured/dropped_blur/dropped_exposure/dropped_dup/dropped_diversity/selected).
- **Seed**: `POST .../seed {frame_id, points:[{x,y,label}], box?, extra?:bool}` -> `{polygon,bbox,area,multi_blob,preview(data URI jpeg),ms,cold_start}`. Frame must be a *selected* frame. 409 `{busy}` while any job runs; 422 if SAM finds nothing; 503 if the worker fails. Seeds saved in `seeds.json` {primary, extra[]}; `GET .../seeds`. Persistent worker `app.sam_server` (cold ~6-13 s, warm ~2 s), released after `SAM_IDLE_S` (300) idle or when any job starts; `GET /sam`, `POST /sam/stop`, `/status.sam`.
- **Propagate**: `POST .../propagate {seed_frame_id?, points?, box?, direction:"both"|"forward"|"backward", imgsz:512}` (omit seed fields to use saved seeds incl. extra re-prompt seeds; each frame is tracked from the nearest seed). Engine: ultralytics 8.4.226 `SAM2VideoPredictor` on short mp4 clips (long side 640) that start at the seed frame (prompt applies to the first clip frame; points shape (1,K,2)). Re-run = re-propagate; manual statuses/edited polygons are preserved.
- **Label** `labels/<fid>.json`: {fid, polygon (px of the jpg), bbox, area, status auto|accepted|rejected, flags[], seed, score (=motion-compensated IoU to the neighbour toward the seed), w, h, manual?, edited?}. Flags: lost, tiny (<0.2% frame), too_large (>3x seed area), multi_blob, edge_touch, area_jump (>2.5x), bbox_jump (centre shift >0.5 bbox), low_iou (<0.5 after bbox alignment). **Hard flags (lost, tiny) default to status rejected**, others auto; the build skips auto labels flagged `too_large` (e.g. hand included) unless a human accepted them. (`low_iou` meaning changed from SAM predicted IoU, which the video predictor does not provide.)
- `GET .../labels[?polygons=1]` -> `{labels:[{fid,status,flags,area,bbox,seed,score,thumb,preview,(polygon)}], summary:{total,auto,accepted,rejected,flagged,flag_counts}}`; `GET .../preview/<fid>.jpg?w=480` overlay image; `PATCH .../labels/<fid> {status}|{polygon}` (polygon edit => status accepted, edited); `POST .../labels/bulk {fids,status}`.
- **Build**: `POST /datasets/build {object_ids, name?, imgsz?(imgsz_hint), augmentation:{copy_paste_per_image:3 (alias copy_paste_multiplier), bg_only_fraction:0.1, flip, hsv, scale_range:[0.6,1.4] (alias scale), rotate_deg:15 (alias rotate), blur_max, noise_max, jpeg_quality:[55,95], distractor_prob, extra_object_prob, background_sources, min_visible, realistic_paste:true, shadow_prob:0.35, color_match:0.6, feather_px:4}, val_policy:"val_sessions"|"time_blocks", seed}` -> job type `dataset`; result `{dataset_id, counts, train_images, val_images, warnings, seconds}`. Uses status auto+accepted. Val = original frames of val sessions; fallback time blocks (middle + end, 3-frame gaps) with an explicit `WARNING` in `warnings`. Cutouts and backgrounds come only from the train partition (never val). Files: `images|labels/{train,val}`, `data.yaml`, `build.json` (= `build_report.json`: settings, per-class original/augmented/val counts, warnings, seed), `contact.jpg`. Images are stored with long side max(640, imgsz). `GET /datasets/{did}` (build.json), `GET /datasets/{did}/contact.jpg`, `DELETE /datasets/{did}`; `GET /datasets` now lists name/classes/train_images/val_images.
- **Realistic pasting (V5, `augment.compose`, `realistic_paste` default true)**, per pasted object, before the existing
  HSV jitter / after placement: (1) *colour/lighting match*: the object's LAB mean/std move toward the statistics of the
  background region around the paste location (object box grown 1.6x) by `color_match x U(0.5, 1)` (mean shifts capped at
  L 35 / a,b 12, contrast ratio 0.7..1.4, colour-channel contrast 0.85..1.15); (2) *soft shadow* with probability
  `shadow_prob`: the object mask squashed (0.55..0.9) toward its bottom edge, sheared, offset down by 3..12% of the
  object size, blurred (sigma 4..10% of the size) and darkened at opacity 0.15..0.4 under the object; (3) *feathered
  edges*: alpha = min(alpha, Gaussian(alpha, sigma = width/2)) with width = `feather_px` x min(1, size/80 px) x U(0.6, 1)
  (>= 1 px) - the soft ramp grows inward only, so no source background leaks in. Labels are still taken from the object
  mask (unchanged). Realism draws come from their own seeded stream (`[seed, 6, i]`), so placements, labels and every
  other draw are identical with it on or off; `realistic_paste:false` reproduces the pre-V5 dataset byte for byte.
  Params (validated in `norm_aug`; saved settings without them get the defaults): `realistic_paste` bool,
  `shadow_prob` 0..1 (0.35), `color_match` 0..1 (0.6), `feather_px` 0..8 (4). UI: Train > Advanced "Realistic pasting"
  + "Shadow probability". `build.json` also records `val_basis {class: "validation_session"|"held_out_frames"}`.
- **Jobs (all types)** emit `progress.{phase,done,total,pct_total,eta_s,elapsed_s}`; select/propagate/dataset jobs use state `training` while running (as in section 4.5). Housekeeping: `DELETE /objects/{oid}`, `DELETE .../sessions/{sid}` (409 if used by a running job), `GET /storage` {free_disk_mb, objects[{id,name,bytes}], datasets[], models_bytes, jobs_bytes}.

## 9. Phase 3 (detector integration + Train tab) - historical; the detector part and the single page are SUPERSEDED by section 10
**Detector** (`detector/app/{custom,server,detector}.py`, tests `detector/tests/test_custom.py`)
- `CustomSlot` polls `/data/models/active.json` (stat only, every 2 s, in a separate loader thread). On change it loads the ONNX there and swaps `(Detector, info)` as one tuple; the old model serves meanwhile. Missing file / invalid JSON / `id:null` / load error => slot empty (logged, never raises; a failed load for an unchanged file is retried every 30 s). Class names: ONNX metadata `names`, fallback `active.json classes`. Input size = ONNX input shape (`Detector.size`; proto stride derived from the proto width), COCO models unchanged (640).
- WS: `{"type":"config","model":"custom"}` selects it. Replies carry `"model":"custom","model_id":<id>,"classes":<count>`. If no custom model is active the reply is `{"error":"custom model unavailable"}` (the UI then falls back to COCO). `exclude` is per-model: the page's COCO ids are ignored for `custom` (server) and never sent (UI).
- Availability: **HTTP `GET /api/detector/info`** (Caddy rewrites to detector `/info`) => `{"custom": {"id","name","classes":[..],"imgsz","updated"} | null}`. No WS `models` message (section 5.4 optional part not implemented). The page polls it every 4 s on the Detect tab.
**Web UI** (`gateway/web/`): `index.html` (tabs Detect/Train, job badge, toast), `app.js` (model selector COCO Fast / COCO Accurate / Custom, exclude per model, `window.YC` bridge), `trainlib.js` (pure helpers, UMD, Node-tested in `gateway/tests/trainlib.test.js`), `train-api.js` (REST client, `watchJob` = SSE with polling fallback, DOM toolkit), `train-charts.js`, `train.js` (shell, stepper, global job poll + badge, Objects step), `train-record.js` (Record, Select), `train-label.js` (Outline, Review), `train-train.js` (settings/benchmark/estimate/build/live dashboard, Results/models), `train.css`.
- State is restored from the server (objects, sessions, jobs) plus `localStorage.yc_train` (step, object, role, selected objects, running train job id, pending build settings) and `yc_settings` (training settings). Hash `#train` opens the Train tab.
- **Sessions**: both the train and the val session need their own outline (one click each) and review, because the dataset build only uses labelled frames of val sessions; the Review step then offers "Next: outline session 2".
- Recorded frames get the Detect tab's brightness filter applied (same domain the detector sees). Frames are JPEG q0.85, long side <= 960, ~5 fps, batches of <=10 per request.
- Test hooks (not changing defaults): `?rec_s=<seconds>` shortens the recording (default 30), `?countdown=<s>` (default 3).
- Propagate writes `labels/` only at the end of the job, so the "live" strip during labelling shows the selected frames lighting up as `progress.done` advances (processing order: seed -> forward -> backward), not label previews.
- Benchmark button: runs only the chosen imgsz/batch (~1 min) unless "full" is ticked; NOTE a benchmark run overwrites `/data/benchmark.json` (a one-row benchmark replaces the 6-row one).
- Not implemented: sample predictions on validation images (no trainer endpoint; skipped), per-class precision/recall (the trainer only reports overall metrics; the Results table shows overall metrics vs the previous model plus per-class instance counts), job deletion (no DELETE /jobs endpoint).

## 10. Module split - as implemented (supersedes sections 5, 6 step 7 and the detector/page parts of 9)
Architecture, detector API and the package format: [architecture.md](architecture.md).
- Trainer and detector are independent modules: own UI, own API, own volume (`trainer-data`, `detector-data`), no runtime link. `active.json`, `POST /models/active`, the detector's `CustomSlot` polling and `/api/detector/info` are gone.
- **Export**: `GET /api/train/models/{id}/export` -> `yolo-cam-model-<name>-<version>.zip` with exactly `model.onnx` + `manifest.json` (`schema_version` 1, id, name, version, classes, imgsz, task, created, exported, base, metrics, best_epoch, dataset_counts, sha256 of model.onnx, onnx_bytes, producer). Never `best.pt`, never images. Header `X-Model-Sha256`. Code: `trainer/app/export.py`, tests `trainer/tests/test_export.py`.
- The detector installs packages with `python -m app.install_model` (support CLI) or, temporarily, its UI "Import model" button / `POST /api/detect/models/import` (flag `DETECTOR_ALLOW_IMPORT`, default on, no auth). Several custom models can be installed; the Detect UI selector lists COCO Fast/Accurate + each one; WS `model` = `custom:<id>` (or `custom` = newest).
- **Train UI** (`trainer/web/`, served by the trainer at `/train/`): `index.html` (section tabs Train / System updates, job badge, toast; `system.js` + `systemlib.js` = the System updates tab, see docs/architecture.md), `base.css` (small copy of the page basics), `train.css`, `trainlib.js` (pure helpers, Node-tested in `trainer/tests/web/trainlib.test.js`), `train-api.js` (REST client incl. `exportUrl`), `train-camera.js` (own getUserMedia + camera picker; replaces the old `window.YC` bridge), `train-charts.js`, `train.js` (shell, stepper, job badge, own toast), `train-record.js` (Record with camera + brightness controls, Select), `train-label.js`, `train-train.js` (Train dashboard, Results with Export/Delete). The `#train` hash and `yc:tab` events are gone.
- Recorded frames still get the brightness filter (`localStorage.yc_bright`, default 1.4; slider on the Record step) so the training domain matches what a detector with the same setting sees.
- Fonts: `Arial.ttf` / `Arial.Unicode.ttf` are baked into `/usr/share/fonts/truetype/ultralytics/` (found by `check_font` via matplotlib's font list; `MPLCONFIGDIR=/tmp/matplotlib`), so dataset checks no longer download fonts at runtime.

## 11. Teaching moved to the detector - as implemented (supersedes 4.1-4.2, 6 steps 1-4, the recording/labelling parts of 8 and 9)
Details: [architecture.md](architecture.md) (detector teach API, submission format, update server routes, trainer import).
- **Detector** "Teach a new object" tab: Objects -> Record (train session, then val session on a different background) -> Select -> Outline (SAM2 click points incl. negative clicks, propagation) -> Review (accept/reject/range, flags, re-seed) -> **Send**. Same store layout, limits (5 objects, 400 frames/session, image checks) and label rules as section 8. SAM2 runs only in the subprocesses `app.teach.sam_server` / `app.teach.worker` (torch never in the detection process). UI files: `detector/web/{teachlib,teach-api,teach-camera,teach-record,teach-label,teach}.js`, `teach.css`; tests `detector/tests/test_teach_*.py`, `detector/tests/web/teachlib.test.js`.
- **Send** = submission zip (schema_version 1) -> `POST /api/updates/submissions` with the client key; local data is deleted only after the receipt (submission id + SHA-256) matches.
- **Trainer** = Objects (imported, read-only) / Train / Results. `app/submissions.py` imports submissions (poll `SUBMISSIONS_POLL_S`, default 60 s, + `POST /api/train/submissions/check`), converts them into `objects/<oid>/` (object.json gains `customer`, `class_name`, `submission_id`, `received`; labels keep status auto|accepted) and deletes them on the update server. Imported objects get a unique name (pen, pen2, pen3...; the typed name is kept as `taught_name`). `dsbuild` is unchanged except class names (repeats numbered the same way, as a safety net); `build.json` gains `customers`. Trainer object routes: `GET /objects`, `GET|DELETE /objects/{oid}`, read-only `.../sessions/{sid}`, frames, thumbs, preview, labels. No camera, no SAM, no `select`/`propagate` jobs in the trainer.
- Training is started by hand; Publish is unchanged (its customers field is prefilled from the dataset's `customers`).

## 12. Background photo library (V6)
Code: `trainer/app/{library,libfetch,library_api}.py`, `dsbuild.py`, `worker.py` (kind `library`), UI `web/train-library.js` (tab
**Backgrounds**, `#backgrounds`). Light process: no torch in the API; the COCO check runs in the worker.
- **Source**: [madebyollin/megalith-10m](https://huggingface.co/datasets/madebyollin/megalith-10m) (~9.58 M rows; columns
  `url` (Flickr 500 px), `url_highres` (1024 px, `_b`), `url_source` (Flickr page); config `default`, split `megalith`),
  read through `https://datasets-server.huggingface.co/{info,rows}` (JSON; no parquet / new library). Random offsets, 20
  rows each. Licence: photos labelled CC0 1.0 or Public Domain Mark on Flickr - the label is the uploader's; it can be
  wrong. Company-only data; legal check before selling models trained with it.
- **Volume**: `library/index.json` `{version, photos: {id: {id, state, reason, note, added, reviewed, source, url, page,
  licence, w, h, bytes, hash, coco, person, checked}}, seen: [ids]}`, `library/photos/<id>.jpg` (long side <= 640, q85),
  `library/thumbs/<id>.jpg` (<= 240). id = sha1(Flickr page)[:16]. Index changes: lock file (`library/.lock`, O_EXCL,
  stale after 60 s) + atomic replace (API process and fetch worker both write). `GET /storage` has `library_bytes`.
- **States**: `pending` (every new photo; never approved automatically), `approved`, `rejected` (files deleted, record +
  hash kept: never fetched again), `filtered` (pre-filter reason; files kept, can be approved by hand).
- **Fetch job** (`POST /api/train/library/fetch {count: 1..3000, default 1000}` -> 201 job type `library`; one job at a time;
  cancel = the normal job cancel; photos already committed stay). Per candidate: download `url_highres` (fallback `url`),
  `https://*.staticflickr.com` only (a redirect elsewhere = deleted photo), timeout 20 s, cap 15 MB, 2 tries (network / 429
  / 5xx), <= 4 downloads at a time; JPEG/PNG magic + full decode (cv2); original short side >= 320 and aspect <= 2;
  average-hash near-duplicate (<= 4 bits) against every library photo -> skipped (id remembered in `seen`, except network
  errors). Then `black and white` (mean saturation < 12), `few colours` (< 150 15-bit colours at 160 px), `large flat
  areas` (> 40% of pixels with 3x3 range <= 1), `text-like` (Canny density > 0.1 and two grey levels > 50%) -> filtered.
  COCO check (`yolo26n-seg.pt` from `/weights`, conf 0.15, 640): a person at conf >= 0.35, or >= 0.15 covering >= 5% of the
  photo -> filtered `person (confidence x)`; labels at conf >= 0.3 are stored in `coco`. If the detector cannot load or
  fails, photos stay `pending` with `note: "not checked for people (...)"` (`checked: false`) - the page counts them.
  Stops after `count` new pending photos or `count*4+40` candidates. Progress: `progress {done: added, total: count}`;
  result `{added, filtered, skipped, skip_reasons, candidates, download_errors, unchecked, person_check, library}`.
- **API** (`/api/train/library`): `GET` -> `{counts: {pending, approved, rejected, filtered, unchecked}, bytes, active_job}`;
  `GET /photos?state=pending|approved|filtered|rejected|all&page=&per_page=60` (newest first; `all` = without rejected);
  `GET /photos/{id}/thumb.jpg|photo.jpg` (`Cache-Control: private, max-age=86400`); `POST /review {ids <= 500, state:
  pending|approved|rejected}` -> `{changed, skipped, missing, counts}`; `POST /reject-filtered`; `POST /fetch`. POSTs:
  same-origin rule.
- **Dataset build**: `augmentation.library_bg` (bool, default true) and `library_bg_share` (0..1, default 0.5; saved settings
  without them get the defaults). Approved photos only, sorted by id, minus photos whose `coco` labels match a class being
  trained (case-insensitive word match after dropping trailing digits, plus `library.SYNONYMS`: cup/mug, cell
  phone/phone/smartphone, mouse, bottle/flask, keyboard, scissors, book/notebook, laptop, remote, tv/monitor, ...). For
  composite i a library photo replaces the frame/generated background with probability `library_bg_share`, drawn from its
  own stream `[seed, 7, i]` (random crop to the frame aspect + mirror); background-only image k likewise with `[seed, 8, k]`.
  Every other draw is unchanged: placements and labels are the same as without the library, and with no usable photo
  (none approved, `library_bg:false` or share 0) the dataset is byte-identical to V5 (tested; also compared against the
  V5 code). Library photos are used for TRAIN images only (validation = the customers' validation frames). `build.json`:
  `library_photos_used` and `counts.library {photos_used, composites, background_only, available, approved,
  skipped_similar}`.

### V6: held-out test set
Validation picks the best epoch and (since V5) the per-object thresholds, so validation scores are optimistic. A
**test split** is checked once, after everything is fixed.
- **Build option** `test_split` (bool, default true; `POST /datasets/build {..., test_split}`; null/junk -> true; Train >
  Advanced "Held-out test set", saved settings without it get the default). Per class (`app/dsbuild.py`):
  - `separate_session`: the object has >= 3 recording sessions -> one whole session that is neither the training session
    nor the validation session in use (validation-role recordings first, then a `sha256(seed:object:session)` order),
    if it has >= 5 usable labels. Training and validation are then unchanged.
  - `time_block` (fallback): a contiguous block of max(5, 12 %) of the training frames starting at 15 % of the clip,
    with 3 frames dropped on both sides (near-duplicates never in train). Only if the block is <= 20 % of the clip.
  - `too_few`: neither possible (e.g. < 25 training frames) -> no test for that class. `off`: test_split false.
  - Test images are the REAL frames only (scaled + written like validation frames): no copy-paste, augmentation,
    library photo or synthetic background, never a paste source or background. Written to `images/test` +
    `labels/test` (`c<k>_x_<fid>`), **not** in `data.yaml`: Ultralytics only uses `test:` for `val(split="test")`, but
    leaving it out means no Ultralytics version can ever touch it. `build.json`: `settings.test_split`, `test_images`,
    `counts.test_images`, `counts.per_class[c].test`, `test_basis {class: separate_session|time_block|too_few|off}`;
    `GET /datasets` and the build job result also carry `test_images`. The validator checks `images/test` like the other
    splits when it exists (counts gain `test_images`, `test_background`, `per_class[c].test`).
  - `test_split:false` builds the pre-V6 dataset byte for byte (tested: digest equal to a build whose classes are all
    `too_few`; also compared against the V6-tip code with a two-object fixture).
- **Final evaluation** (`app/thresholds.evaluate_test`, worker after the thresholds): the final best.pt on the test images
  (same prediction glue as the thresholds, conf 0.05), each class at its own threshold (0.35 without one), same greedy
  matching (IoU >= 0.5 on boxes). meta.json `test_info {images, iou, default_threshold, seconds, classes: {class:
  {basis, status: ok, threshold, instances, found, missed, false, precision, recall} | {basis, status: too_few|off}}}`.
  A false detection is a prediction of the class matching none of its objects on any test image. Any error ->
  `test_info {error}`; the training still succeeds.
- **Not exported**: `test_info` stays in meta.json (Results page only). The package manifest is unchanged, so V1-V5
  detectors install V6 packages as before (the manifest is built from a fixed key list; `dataset_counts` may carry the
  extra test counts, an informational dict every detector only type-checks).
- **Results page**: "Test (held-out frames)" table per object ("found 47/50 · 1 false", precision, recall, validation
  recall, "separate recording" / "separate time block"); a red line when test recall is > 0.15 below the validation
  recall ("Much worse than validation - the model may have learned the recordings, not the object."); older models:
  "No test set (trained before V6)".

