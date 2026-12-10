# syntax=docker/dockerfile:1
# --- throwaway export stage: torch + ultralytics, never shipped ---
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

# --- runtime base ---
FROM python:3.11.15-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 DETECTOR_DATA=/data
COPY requirements.txt /tmp/
RUN pip install -r /tmp/requirements.txt
WORKDIR /app
COPY app/ /app/app/
COPY web/ /app/web/

# --- test stage (pytest only here) ---
FROM base AS test
COPY requirements-dev.txt /tmp/
RUN pip install -r /tmp/requirements-dev.txt
COPY tests/ /app/tests/
RUN python -m pytest -v /app/tests

# --- final runtime ---
FROM base AS runtime
COPY --from=export /w/fast.onnx /w/accurate.onnx /models/
# /data = this detector's own registry of installed custom models (named volume; initialised with uid 10001 from here)
RUN useradd -r -u 10001 app && mkdir -p /data/models && chown -R 10001:10001 /data
USER app
EXPOSE 8765
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/detect/health', timeout=2)"
# --ws-max-size: same 8 MiB frame cap as before; no access log (healthchecks would flood it)
CMD ["python", "-m", "uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8765", "--ws-max-size", "8388608", "--no-access-log", "--no-server-header"]
