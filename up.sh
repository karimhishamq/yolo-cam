#!/usr/bin/env bash
# ./up.sh            customer setup: detector only          -> http://localhost:<DETECT_PORT>/detect/
# ./up.sh company    company setup: trainer + detector
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-detector}
case "$mode" in detector|company) ;; *) echo "usage: $0 [company]" >&2; exit 2 ;; esac
pick_port() {
  local p py
  for py in python3 python; do
    if command -v "$py" >/dev/null 2>&1; then
      "$py" -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])' && return 0
    fi
  done
  # no python: probe random ports with bash /dev/tcp
  for _ in $(seq 1 50); do
    p=$((20000 + RANDOM % 40000))
    if ! (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null; then echo "$p"; return 0; fi
  done
  return 1
}
dport=$(pick_port) || { echo "could not find a free port" >&2; exit 1; }
# keep other settings in .env (e.g. DETECTOR_ALLOW_IMPORT, TORCH_THREADS); rewrite only the ports
{ [ -f .env ] && grep -vE '^(PORT|DETECT_PORT|TRAIN_PORT)=' .env || true; } > .env.tmp
echo "DETECT_PORT=$dport" >> .env.tmp
services=(yolo-cam-detector)
profile=()
if [ "$mode" = company ]; then
  tport=$(pick_port)
  printf 'TRAIN_PORT=%s\n' "$tport" >> .env.tmp
  services+=(yolo-cam-trainer)
  profile=(--profile company)
fi
mv .env.tmp .env
docker compose ${profile[@]+"${profile[@]}"} up -d --build
for i in $(seq 1 120); do
  ok=1
  for s in "${services[@]}"; do
    [ "$(docker inspect -f '{{.State.Health.Status}}' "$s" 2>/dev/null || true)" = healthy ] || ok=0
  done
  if [ $ok = 1 ]; then
    echo "Detect:  http://localhost:$dport/detect/"
    if [ "$mode" = company ]; then echo "Train:   http://localhost:$tport/train/"; fi
    exit 0
  fi
  sleep 2
done
echo "Services not healthy: ${services[*]}" >&2; exit 1
