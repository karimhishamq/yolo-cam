# syntax=docker/dockerfile:1
# --- throwaway export stage: torch + ultralytics, exports the built-in COCO models to ONNX ---
FROM python:3.11.15-slim AS export
RUN apt-get update && apt-get install -y --no-install-recommends libxcb1 libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir ultralytics==8.4.226 onnx==1.23.2 onnxslim==0.1.99 opencv-python-headless==4.10.0.84 \
    --extra-index-url https://download.pytorch.org/whl/cpu
WORKDIR /w
# Default: instance-segmentation models. For box-only: --build-arg FAST_WEIGHTS=yolo26n.pt --build-arg ACCURATE_WEIGHTS=yolo26s.pt
ARG FAST_WEIGHTS=yolo26n-seg.pt
ARG ACCURATE_WEIGHTS=yolo26s-seg.pt
RUN python - <<EOF
import shutil
from ultralytics import YOLO
for w, out in (("${FAST_WEIGHTS}", "fast"), ("${ACCURATE_WEIGHTS}", "accurate")):
    p = YOLO(w).export(format="onnx", imgsz=640, nms=False, simplify=True)
    shutil.copy(p, f"/w/{out}.onnx")
EOF

# --- SAM weights for teaching (same retrying download step the trainer image used) ---
FROM export AS sam-weights
# Retried with growing pauses: github.com release downloads are refused intermittently on some networks, and a
# transient refusal used to fail the whole build. A partial file is removed before each retry.
RUN mkdir /weights && cd /weights && python - <<EOF
from ultralytics.utils.downloads import attempt_download_asset
import os, time
for w, must in (("sam2.1_t.pt", 1), ("mobile_sam.pt", 0)):
    p, last = "/weights/" + w, None
    for attempt, pause in enumerate((0, 10, 30, 60, 120)):
        time.sleep(pause)
        try:
            attempt_download_asset(p)
            if os.path.exists(p) and os.path.getsize(p) > 1_000_000:
                break
            last = "missing or truncated file"
        except Exception as e:
            last = e
        print(f"download attempt {attempt + 1} failed: {w}: {last}", flush=True)
        if os.path.exists(p):
            os.remove(p)
    else:
        print("download failed", w, last, flush=True)
        if must: raise SystemExit(f"could not download {w}: {last}")
    print(w, os.path.getsize(p) if os.path.exists(p) else "MISSING", flush=True)
EOF
RUN chmod -R a+rX /weights

# --- runtime base (detection: onnxruntime only) ---
FROM python:3.11.15-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 DETECTOR_DATA=/data
COPY requirements.txt /tmp/
RUN pip install -r /tmp/requirements.txt
WORKDIR /app
COPY app/ /app/app/
COPY web/ /app/web/
# the launcher (container entry point, supervises the detector and switches software versions); never part of a package.
# ONE shared package at the repo root (../launcher, also used by the trainer image), passed in as the named build context
# "launcher": compose.yaml `additional_contexts: {launcher: ./launcher}`; by hand:
#   docker build --build-context launcher=./launcher --target test ./detector
COPY --from=launcher *.py /app/launcher/

# --- test stage (pytest only here; no torch: the teaching tests use fake SAM / job workers) ---
FROM base AS test
COPY requirements-dev.txt /tmp/
RUN pip install -r /tmp/requirements-dev.txt
COPY tests/ /app/tests/
RUN python -m pytest -v /app/tests

# --- final runtime: + torch(CPU)/ultralytics and the SAM weights, used ONLY by the teaching subprocesses ---
# Detection keeps using onnxruntime in the server process; torch is imported only by `python -m app.teach.sam_server`
# and `python -m app.teach.worker`. Image ~3.5 GB (owner decision). Ultralytics is AGPL-3.0: review before distribution.
FROM base AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libxcb1 libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-teach.txt /tmp/
# requirements.txt again: keeps its pins (numpy, opencv-python-headless, onnxruntime) in force while torch/ultralytics resolve
RUN pip install -r /tmp/requirements.txt -r /tmp/requirements-teach.txt --extra-index-url https://download.pytorch.org/whl/cpu \
    && python -c "import onnxruntime, numpy, cv2, torch, ultralytics; print('numpy', numpy.__version__, 'torch', torch.__version__)"
COPY --from=sam-weights /weights /weights
COPY --from=export /w/fast.onnx /w/accurate.onnx /models/
# read-only rootfs: Ultralytics / matplotlib need writable config dirs (tmpfs /tmp); weights load by absolute path, offline
ENV WEIGHTS_DIR=/weights YOLO_CONFIG_DIR=/tmp/Ultralytics MPLCONFIGDIR=/tmp/matplotlib YOLO_OFFLINE=1
# DETECTOR_BASE: id of everything a software package does not carry (Python, libraries, system packages, launcher),
# derived from this Dockerfile, the requirements files and launcher/*.py (see launcher/base.py). A software package runs
# only on an image with the same base; tools/build_package.py --module detector computes the same id from the working tree.
COPY Dockerfile requirements.txt requirements-teach.txt /tmp/basesrc/
RUN python -m launcher.base /tmp/basesrc /app/launcher > /app/launcher/BASE && echo "DETECTOR_BASE $(cat /app/launcher/BASE)" \
    && rm -rf /tmp/basesrc
# /data = this detector's own volume: installed custom models (/data/models), teaching data (/data/teach), detector
# software versions + launcher state (/data/software)
RUN useradd -r -u 10001 app && mkdir -p /data/models /data/teach /data/software && chown -R 10001:10001 /data
USER app
EXPOSE 8765
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/detect/health', timeout=2)"
# The launcher runs `uvicorn app.server:app --host 0.0.0.0 --port 8765 --ws-max-size 8388608 --no-access-log
# --no-server-header` as its child (built-in /app or an installed version from /data/software/versions), forwards
# SIGTERM to it and rolls back versions that do not become healthy. Without it: python -m uvicorn ... as before.
ENV DETECTOR_PORT=8765
CMD ["python", "-m", "launcher"]
