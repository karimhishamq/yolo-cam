# syntax=docker/dockerfile:1
# --- base: torch(CPU) + ultralytics + API deps + YOLO weights baked at build time ---
FROM python:3.11.15-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics WEIGHTS_DIR=/weights DATA_DIR=/data MPLCONFIGDIR=/tmp/matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends libxcb1 libgl1 libglib2.0-0 libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install ultralytics==8.4.226 onnx==1.23.2 onnxslim==0.1.99 opencv-python-headless==4.10.0.84 \
    fastapi==0.115.6 "uvicorn[standard]==0.34.0" python-multipart==0.0.20 httpx==0.28.1 pyyaml cryptography==44.0.0 \
    --extra-index-url https://download.pytorch.org/whl/cpu
# YOLO base weights baked in: runtime needs no network. (No SAM weights: labelling with SAM2 happens in the detector's
# "Teach a new object" section; the trainer only receives labelled objects through the update server.)
# Retried with growing pauses: github.com release downloads are refused intermittently on some networks, and a
# transient refusal used to fail the whole build. A partial file is removed before each retry.
RUN mkdir /weights && cd /weights && python - <<EOF
from ultralytics.utils.downloads import attempt_download_asset
import os, time
for w, must in (("yolo26n-seg.pt", 1), ("yolo26s-seg.pt", 1)):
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
# Fonts baked in: Ultralytics check_font() (called by check_det_dataset at every training/benchmark start) otherwise
# downloads Arial*.ttf at runtime into YOLO_CONFIG_DIR (a tmpfs) and fails offline. In 8.4.226 check_font accepts any
# font in matplotlib's font list whose path contains the name; matplotlib scans /usr/share/fonts recursively.
# MPLCONFIGDIR=/tmp/matplotlib: matplotlib's font cache needs a writable dir on the read-only rootfs.
# Retries + a second source: github.com release downloads are refused intermittently on some networks.
RUN mkdir -p /usr/share/fonts/truetype/ultralytics && python - <<EOF
import os, time, urllib.request
from ultralytics.utils import ASSETS_URL
dst = "/usr/share/fonts/truetype/ultralytics"
for f in ("Arial.ttf", "Arial.Unicode.ttf"):
    last = None
    for attempt in range(4):
        for base in (ASSETS_URL, "https://ultralytics.com/assets"):
            try:
                urllib.request.urlretrieve(f"{base}/{f}", f"{dst}/{f}.part")
                assert os.path.getsize(f"{dst}/{f}.part") > 100_000, "truncated download"
                os.replace(f"{dst}/{f}.part", f"{dst}/{f}")
                print(f, "from", base, flush=True)
                break
            except Exception as e:
                last = e
                print("font download failed:", base, f, e, flush=True)
        else:
            time.sleep(5 * (attempt + 1))
            continue
        break
    else:
        raise SystemExit(f"could not download {f}: {last}")
EOF
# must resolve to the baked system font, never to a fresh download (YOLO_CONFIG_DIR is empty here)
RUN chmod -R a+rX /usr/share/fonts/truetype/ultralytics && MPLCONFIGDIR=/tmp/mpl-check YOLO_CONFIG_DIR=/tmp/yolo-check python - <<EOF && rm -rf /tmp/mpl-check /tmp/yolo-check
from ultralytics.utils.checks import check_font
for f in ("Arial.ttf", "Arial.Unicode.ttf"):
    p = str(check_font(f))
    print(f, "->", p)
    assert p.startswith("/usr/share/fonts/truetype/ultralytics/"), p
EOF
WORKDIR /app
COPY app/ /app/app/
COPY web/ /app/web/
# the launcher (container entry point, supervises the trainer and switches trainer software versions; cryptography above
# verifies the signed packages); never part of a package. ONE shared package at the repo root (../launcher, also used by
# the detector image), passed in as the named build context "launcher": compose.yaml `additional_contexts:
# {launcher: ./launcher}`; by hand:  docker build --build-context launcher=./launcher --target test ./trainer
COPY --from=launcher *.py /app/launcher/

# --- test stage (pytest only here; tests never import torch) ---
FROM base AS test
COPY requirements-dev.txt /tmp/
RUN pip install -r /tmp/requirements-dev.txt
COPY tests/ /app/tests/
COPY tools/ /app/tools/
RUN python -m pytest -q /app/tests

# --- final runtime ---
FROM base AS runtime
RUN useradd -r -u 10001 -m -d /nonexistent-home app 2>/dev/null; mkdir -p /data && chown 10001:10001 /data
COPY tools/ /app/tools/
# TRAINER_BASE: id of everything a trainer software package does not carry (Python, libraries, system packages, launcher),
# derived from this Dockerfile and launcher/*.py (see launcher/base.py). A trainer package runs only on an image with the
# same base; tools/build_package.py --module trainer computes the same id from the working tree.
COPY Dockerfile /tmp/basesrc/
RUN python -m launcher.base --module trainer /tmp/basesrc /app/launcher > /app/launcher/BASE && echo "TRAINER_BASE $(cat /app/launcher/BASE)" \
    && rm -rf /tmp/basesrc
USER 10001
EXPOSE 8800
HEALTHCHECK --interval=15s --timeout=4s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8800/api/train/health', timeout=3)"
# The launcher runs `uvicorn app.main:app --host 0.0.0.0 --port 8800 --log-level warning --timeout-graceful-shutdown 5` as
# its child (built-in /app or an installed trainer version from /data/software/versions), forwards SIGTERM to it (the app
# then stops a running job's workers and records the job as interrupted) and rolls back versions that do not become
# healthy. Without it: python -m uvicorn app.main:app ... as before (everything works except switching versions).
ENV TRAINER_PORT=8800
CMD ["python", "-m", "launcher", "--module", "trainer"]
