"""Heavy-job subprocess entry: python -m app.worker {train|benchmark|bench-one|dataset|library} <job_dir> [--resume]
Emits JSON-line events on stdout prefixed with '@@EV '. The only module that imports torch/ultralytics."""
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from . import dataset
from .config import Config
from .util import now_iso, read_json, slug, write_json_atomic


def emit(**kw):
    print("\n@@EV " + json.dumps(kw), flush=True)   # leading newline: tqdm bars on the shared pipe have none


def _setup(cfg):
    import torch
    torch.set_num_threads(cfg.threads)
    from ultralytics import settings
    try:
        settings.update({"sync": False, "tensorboard": False, "wandb": False, "mlflow": False, "comet": False,
                         "clearml": False, "dvc": False, "neptune": False, "raytune": False, "hub": False})
    except Exception as e:                                   # settings keys vary by version
        print("settings.update:", e)
    os.environ.setdefault("YOLO_OFFLINE", "1")


FIT_W = {"precision": 0, "recall": 0, "mAP50": 0.1, "mAP50_95": 0.9}


def _clean(metrics: dict) -> dict:
    out = {}
    for k, v in metrics.items():
        if k.startswith("metrics/"):
            n = k[8:].replace("(B)", "_box").replace("(M)", "_mask").replace("-", "_")
            out[n] = round(float(v), 5)
    return out


def _loss_dict(metrics, prefix):
    return {k.split("/", 1)[1].replace("_loss", ""): float(v) for k, v in metrics.items() if k.startswith(prefix + "/")}


def _cg_mb():
    from .resources import cgroup_mem_mb
    return cgroup_mem_mb()[1]


def best_from_csv(csv_path: Path):
    """Best row (segment fitness = 0.1*mAP50 + 0.9*mAP50-95, box + mask) from Ultralytics results.csv."""
    best = None
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            row = {k.strip(): v for k, v in row.items()}
            try:
                fit = sum(float(row[f"metrics/{m}({s})"]) * w for s in "BM" for m, w in (("mAP50", 0.1), ("mAP50-95", 0.9)))
            except (KeyError, ValueError):
                continue
            if best is None or fit >= best[0]:
                best = (fit, row)
    if not best:
        return None, {}
    row = best[1]
    return int(float(row["epoch"])), _clean({k: v for k, v in row.items() if k.startswith("metrics/")})


def per_object_thresholds(best, ds, imgsz, names):
    """Per-object confidence thresholds on the validation images (app.thresholds). Never fails the training job: any
    error (ultralytics API change, unreadable images...) is recorded as threshold_info.error and the model simply ships
    without thresholds (detectors then use the Conf slider for every object, as before V5)."""
    emit(ev="state", state="exporting", phase="computing per-object thresholds")
    try:
        from . import thresholds
        return thresholds.evaluate_model(best, ds, imgsz, names)
    except Exception as e:  # noqa: BLE001
        print("per-object thresholds failed:", repr(e), flush=True)
        return {}, {"error": f"{type(e).__name__}: {e}"[:300]}


def held_out_test(best, ds, imgsz, names, thr):
    """Final model on the held-out TEST frames (V6, app.thresholds.evaluate_test), each class at its own threshold.
    Runs once, after the best epoch and the thresholds are fixed. Never fails the training job: any error is recorded
    as test_info.error."""
    emit(ev="state", state="exporting", phase="testing on held-out frames")
    try:
        from . import thresholds
        return thresholds.evaluate_test(best, ds, imgsz, names, thr)
    except Exception as e:  # noqa: BLE001
        print("held-out test failed:", repr(e), flush=True)
        return {"error": f"{type(e).__name__}: {e}"[:300]}


def run_train(jdir: Path, resume: bool):
    cfg = Config.from_env()
    params = read_json(jdir / "params.json")
    emit(ev="state", state="preparing", phase="loading libraries")
    _setup(cfg)
    from ultralytics import YOLO
    ds = cfg.datasets / params["dataset_id"]
    rep = dataset.validate_dataset(ds)
    if not rep["ok"]:
        emit(ev="error", message="dataset invalid: " + "; ".join(rep["errors"][:3]))
        sys.exit(2)
    t0 = time.time()
    runs = jdir / "runs"
    last = runs / "train/weights/last.pt"
    model = YOLO(str(last if resume else cfg.weights / params["base"]))
    st = {"b": 0}

    def on_train_start(t):
        emit(ev="start", epochs=t.epochs, batches=len(t.train_loader), start_epoch=t.start_epoch + 1,
             time_hours=params.get("time_hours"), patience=params.get("patience"),
             train_images=len(t.train_loader.dataset), val_images=len(t.test_loader.dataset))
        emit(ev="state", state="training", phase="training")

    def on_epoch_start(t):
        st["b"] = 0
        emit(ev="epoch_start", epoch=t.epoch + 1, epochs=t.epochs)

    def _train_loss(t):
        tl = t.tloss
        if isinstance(tl, dict):                       # ultralytics 8.4: name -> value
            items = list(tl.items())
        else:                                          # older: tensor + loss_names
            items = list(zip(getattr(t, "loss_names", range(len(tl))), tl))
        return {str(n).replace("_loss", ""): float(v) for n, v in items}

    def on_batch_end(t):
        st["b"] += 1
        loss = _train_loss(t)
        emit(ev="batch", epoch=t.epoch + 1, batch=st["b"], batches=len(t.train_loader), loss=loss,
             lr=round(float(t.optimizer.param_groups[0]["lr"]), 7))

    def on_epoch_end(t):
        if t.epoch + 1 > t.epochs:       # final validation of best.pt re-fires this callback
            return
        m = t.metrics or {}
        be = getattr(getattr(t, "stopper", None), "best_epoch", None)
        emit(ev="epoch_end", epoch=t.epoch + 1, epochs=t.epochs, metrics=_clean(m), loss=_train_loss(t),
             val_loss=_loss_dict(m, "val"), fitness=None if t.fitness is None else float(t.fitness),
             best_fitness=None if t.best_fitness is None else float(t.best_fitness), best_epoch=be,
             stop=bool(t.stop), lr=round(float(t.optimizer.param_groups[0]["lr"]), 7))

    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_train_epoch_start", on_epoch_start)
    model.add_callback("on_train_batch_end", on_batch_end)
    model.add_callback("on_fit_epoch_end", on_epoch_end)
    if resume:
        model.train(resume=True)
    else:
        ep = int(params["epochs"])
        kw = dict(data=str(ds / "data.yaml"), imgsz=int(params["imgsz"]), epochs=ep, batch=int(params["batch"]),
                  freeze=int(params["freeze"]), patience=int(params["patience"]), workers=int(params["workers"]),
                  device="cpu", project=str(runs), name="train", exist_ok=True, plots=False, cache=True,
                  close_mosaic=max(1, min(10, ep // 6)), verbose=False)
        if params.get("time_hours"):
            kw["time"] = float(params["time_hours"])
        model.train(**kw)
    # ---- export ----
    emit(ev="state", state="exporting", phase="exporting ONNX")
    best = runs / "train/weights/best.pt"
    if not best.exists():
        best = last
    imgsz = int(params["imgsz"])
    onnx_path = Path(YOLO(str(best)).export(format="onnx", imgsz=imgsz, nms=False, simplify=True, device="cpu"))
    mid = params["model_id"]
    tmp = cfg.models / f".tmp-{mid}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    shutil.copy(onnx_path, tmp / "model.onnx")
    shutil.copy(best, tmp / "best.pt")
    be, bm = best_from_csv(runs / "train/results.csv")
    thr, tinfo = per_object_thresholds(best, ds, imgsz, rep["names"])
    test_info = held_out_test(best, ds, imgsz, rep["names"], thr)
    meta = {"id": mid, "name": params["name"], "classes": rep["names"], "imgsz": imgsz, "created": now_iso(),
            "dataset_id": params["dataset_id"], "metrics": bm, "best_epoch": be, "base": params["base"],
            "train": {k: params.get(k) for k in ("epochs", "batch", "freeze", "patience", "time_hours", "workers")},
            "dataset_counts": rep["counts"], "seconds": round(time.time() - t0, 1), "onnx_bytes": (tmp / "model.onnx").stat().st_size}
    if thr:
        meta["thresholds"] = thr
    meta["threshold_info"] = tinfo
    meta["test_info"] = test_info          # trainer-only (Results page); export.manifest() does not copy it
    write_json_atomic(tmp / "meta.json", meta)
    os.rename(tmp, cfg.models / mid)
    emit(ev="model", model_id=mid)
    emit(ev="done", result=meta)


# ---------------- benchmark ----------------
def make_synth_dataset(root: Path, n_train=24, n_val=8, w=640, h=480):
    import cv2
    import numpy as np
    rng = np.random.default_rng(0)
    for split, n in (("train", n_train), ("val", n_val)):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img = (rng.random((h // 8, w // 8, 3)) * 255).astype("uint8")
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
            cx, cy = int(rng.integers(150, w - 150)), int(rng.integers(120, h - 120))
            ax, ay = int(rng.integers(40, 110)), int(rng.integers(40, 90))
            cv2.ellipse(img, (cx, cy), (ax, ay), 0, 0, 360, (30, 200, 240), -1)
            cv2.imwrite(str(root / "images" / split / f"{i}.jpg"), img)
            pts = [(cx + ax * np.cos(a) , cy + ay * np.sin(a)) for a in np.linspace(0, 6.283, 24, endpoint=False)]
            (root / "labels" / split / f"{i}.txt").write_text("0 " + " ".join(f"{x / w:.5f} {y / h:.5f}" for x, y in pts))
    (root / "data.yaml").write_text(f"path: {root}\ntrain: images/train\nval: images/val\nnames:\n  0: obj\n")


def run_bench_one(jdir: Path, imgsz: int, batch: int, epochs=3):
    import resource                  # Linux-only module: imported here so the other job kinds also run elsewhere
    cfg = Config.from_env()
    _setup(cfg)
    from ultralytics import YOLO
    synth = jdir / "synth"
    n_train = len(list((synth / "images/train").glob("*.jpg")))
    n_val = len(list((synth / "images/val").glob("*.jpg")))
    model = YOLO(str(cfg.weights / "yolo26n-seg.pt"))
    s = {"last": None, "dts": [], "bsum": 0.0, "eps": [], "t_ep": None, "peak_cg": 0.0, "b": 0}

    def ep_start(t):
        s["last"], s["t_ep"], s["bsum"], s["b"] = None, time.perf_counter(), 0.0, 0

    def b_end(t):
        now = time.perf_counter()
        s["b"] += 1
        if s["last"] is not None:
            dt = now - s["last"]
            s["bsum"] += dt
            if t.epoch > 0 or s["b"] > 3:
                s["dts"].append(dt)
        s["last"] = now
        cg = _cg_mb()
        if cg:
            s["peak_cg"] = max(s["peak_cg"], cg)

    def ep_end(t):
        s["eps"].append(time.perf_counter() - s["t_ep"])

    model.add_callback("on_train_epoch_start", ep_start)
    model.add_callback("on_train_batch_end", b_end)
    model.add_callback("on_fit_epoch_end", ep_end)
    model.train(data=str(synth / "data.yaml"), imgsz=imgsz, batch=batch, epochs=epochs, freeze=10, workers=2,
                device="cpu", project=str(jdir / "runs"), name=f"b{imgsz}_{batch}", exist_ok=True, plots=False,
                cache=True, verbose=False, patience=100)
    spi = statistics.median(s["dts"]) if s["dts"] else None
    iters = -(-n_train // batch)
    over = max(statistics.median(s["eps"][1:] or s["eps"]) - iters * (spi or 0), 0.0)
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    rc = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    row = {"imgsz": imgsz, "batch": batch, "sec_per_iter": round(spi, 3) if spi else None, "iters_per_epoch": iters,
           "sec_per_epoch_measured": round(statistics.median(s["eps"][1:] or s["eps"]), 2),
           "overhead_s_per_epoch": round(over, 2), "overhead_per_val_img": round(over / max(n_val, 1), 3),
           "peak_rss_mb": round(ru), "peak_child_rss_mb": round(rc), "peak_cgroup_mb": round(s["peak_cg"]),
           "train_images": n_train, "val_images": n_val, "samples": len(s["dts"])}
    print("@@RES " + json.dumps(row), flush=True)


def run_benchmark(jdir: Path):
    cfg = Config.from_env()
    p = read_json(jdir / "params.json")
    emit(ev="state", state="preparing", phase="building synthetic dataset")
    make_synth_dataset(jdir / "synth", n_train=int(p.get("images", 32)))
    combos = [(i, b) for i in p["imgsz_list"] for b in p["batch"]]
    rows = []
    for n, (imgsz, batch) in enumerate(combos):
        emit(ev="bench_progress", done=n, total=len(combos), phase=f"benchmarking imgsz={imgsz} batch={batch} ({n + 1}/{len(combos)})")
        r = subprocess.run([sys.executable, "-m", "app.worker", "bench-one", str(jdir), str(imgsz), str(batch)],
                           capture_output=True, text=True)
        row = None
        for line in r.stdout.splitlines():
            if line.startswith("@@RES "):
                row = json.loads(line[6:])
        if row is None:
            row = {"imgsz": imgsz, "batch": batch, "error": (r.stderr or r.stdout)[-300:]}
            print(f"bench {imgsz}/{batch} failed rc={r.returncode}: {row['error']}", flush=True)
        else:
            rows.append(row)
        emit(ev="bench_row", row=row)
    emit(ev="bench_progress", done=len(combos), total=len(combos), phase="done")
    if not rows:
        emit(ev="error", message="all benchmark combinations failed")
        sys.exit(3)
    b = {"created": now_iso(), "threads": cfg.threads, "cpus": os.cpu_count(), "note": "synthetic dataset, yolo26n-seg, freeze=10, workers=2, cache=ram, measured with other containers running", "rows": rows}
    write_json_atomic(cfg.benchmark, b)
    emit(ev="done", result=b)


def run_dataset(jdir: Path):
    from . import dsbuild
    cfg = Config.from_env()
    p = read_json(jdir / "params.json")
    emit(ev="state", state="preparing", phase="building dataset")
    last = {"t": 0.0}

    def prog(d, t, ph=None):
        now = time.time()
        if now - last["t"] > 0.4 or d >= t:
            last["t"] = now
            emit(ev="progress", done=d, total=t, phase=ph or "building dataset")
    try:
        b = dsbuild.run_build(cfg, p, prog)
    except ValueError as e:
        emit(ev="error", message=str(e))
        sys.exit(2)
    emit(ev="done", result={"dataset_id": b["id"], "counts": b["counts"], "train_images": b["train_images"],
                            "val_images": b["val_images"], "test_images": b.get("test_images", 0),
                            "test_basis": b.get("test_basis", {}), "warnings": b["warnings"], "seconds": b["seconds"],
                            "library_photos_used": b.get("library_photos_used", 0)})


def run_library(jdir: Path):
    """Fetch background photos into the library (app.libfetch). The COCO person/label check uses the baked-in
    yolo26n-seg.pt; if it cannot be loaded the photos still arrive, as pending with a note (never approved)."""
    from . import libfetch
    from .library import Library
    cfg = Config.from_env()
    p = read_json(jdir / "params.json")
    count = int(min(max(int(p.get("count") or 1000), 1), 3000))
    emit(ev="state", state="preparing", phase="loading the person detector")
    detector, derr = None, None
    try:
        _setup(cfg)
        detector = libfetch.yolo_coco_detector(cfg.weights / "yolo26n-seg.pt")
    except Exception as e:  # noqa: BLE001
        derr = f"{type(e).__name__}: {e}"[:200]
        print("person detector unavailable:", derr, flush=True)
    last = {"t": 0.0}

    def prog(d, t, ph):
        now = time.time()
        if now - last["t"] > 0.4 or d >= t:
            last["t"] = now
            emit(ev="progress", done=d, total=t, phase=ph)
    try:
        st = libfetch.run_fetch(Library(cfg.data), count, libfetch.HttpTransport(), detector, derr, prog)
    except libfetch.TransportError as e:
        emit(ev="error", message=str(e))
        sys.exit(2)
    emit(ev="done", result=st)


def main(argv):
    kind, jdir = argv[1], Path(argv[2])
    if kind == "train":
        run_train(jdir, "--resume" in argv)
    elif kind == "benchmark":
        run_benchmark(jdir)
    elif kind == "dataset":
        run_dataset(jdir)
    elif kind == "library":
        run_library(jdir)
    elif kind == "bench-one":
        run_bench_one(jdir, int(argv[3]), int(argv[4]))
    else:
        raise SystemExit(f"unknown job kind {kind}")


if __name__ == "__main__":
    main(sys.argv)
