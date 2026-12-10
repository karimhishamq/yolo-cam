# syntax=docker/dockerfile:1
# yolo-cam update server: API only, no torch / onnxruntime (the detector does the deep ONNX check when it installs).
FROM python:3.11.15-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 UPDATE_DATA=/data
COPY requirements.txt /tmp/
RUN pip install -r /tmp/requirements.txt
WORKDIR /app
COPY app/ /app/app/

# --- test stage (pytest only here) ---
FROM base AS test
COPY requirements-dev.txt /tmp/
RUN pip install -r /tmp/requirements-dev.txt
COPY tests/ /app/tests/
RUN python -m pytest -v /app/tests

# --- final runtime ---
FROM base AS runtime
# /data = releases + client check-ins (named volume update-data; initialised with uid 10001 from here)
RUN useradd -r -u 10001 app && mkdir -p /data && chown -R 10001:10001 /data
USER app
EXPOSE 8900
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8900/api/updates/health', timeout=2)"
CMD ["python", "-m", "uvicorn", "app.server:app", "--host", "0.0.0.0", "--port", "8900", "--no-access-log", "--no-server-header"]
