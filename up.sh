#!/usr/bin/env bash
# ./up.sh            customer setup: detector only          -> http://localhost:<DETECT_PORT>/detect/
# ./up.sh company    company setup: trainer + update server + a test detector (keys for the update server are generated
#                    into .env on first run and kept; the test detector is pointed at http://update-server:8900)
# Detector software signing keys are NOT generated here: a person creates the private key once with
# tools/gen_signing_key.py and keeps it; put the printed public key into .env as DETECTOR_SOFTWARE_PUBKEY.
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
gen_key() {
  local py
  for py in python3 python; do
    if command -v "$py" >/dev/null 2>&1; then "$py" -c 'import secrets;print(secrets.token_hex(24))' && return 0; fi
  done
  od -An -tx1 -N24 /dev/urandom | tr -d ' \n'; echo
}
env_get() { [ -f .env ] && grep -E "^$1=" .env | tail -n 1 | cut -d= -f2- || true; }
dport=$(pick_port) || { echo "could not find a free port" >&2; exit 1; }
# keep other settings in .env (e.g. DETECTOR_ALLOW_IMPORT, TORCH_THREADS, update keys); rewrite only the ports
# (empty update settings are dropped so they can be filled in below)
{ [ -f .env ] && grep -vE '^(PORT|DETECT_PORT|TRAIN_PORT|UPDATE_PORT)=|^(UPDATE_PUBLISH_KEY|UPDATE_CLIENT_KEY|UPDATE_CLIENT_KEYS|UPDATE_SERVER_URL)=$' .env || true; } > .env.tmp
echo "DETECT_PORT=$dport" >> .env.tmp
services=(yolo-cam-detector)
profile=()
if [ "$mode" = company ]; then
  tport=$(pick_port)
  uport=$(pick_port)
  printf 'TRAIN_PORT=%s\nUPDATE_PORT=%s\n' "$tport" "$uport" >> .env.tmp
  # update server keys: generated once, then kept (customers' keys must not change on every start)
  [ -n "$(env_get UPDATE_PUBLISH_KEY)" ] || echo "UPDATE_PUBLISH_KEY=$(gen_key)" >> .env.tmp
  ck=$(env_get UPDATE_CLIENT_KEY)
  if [ -z "$ck" ]; then ck=$(gen_key); echo "UPDATE_CLIENT_KEY=$ck" >> .env.tmp; fi
  cks=$(env_get UPDATE_CLIENT_KEYS)
  if [ -z "$cks" ]; then echo "UPDATE_CLIENT_KEYS=company-test:$ck" >> .env.tmp
  elif ! printf '%s' ",$cks," | grep -q ":$ck,"; then echo "warning: UPDATE_CLIENT_KEY is not listed in UPDATE_CLIENT_KEYS - the test detector will be refused" >&2; fi
  [ -n "$(env_get UPDATE_SERVER_URL)" ] || echo "UPDATE_SERVER_URL=http://update-server:8900" >> .env.tmp
  services+=(yolo-cam-trainer yolo-cam-update-server)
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
    if [ "$mode" = company ]; then
      echo "Train:   http://localhost:$tport/train/"
      echo "Updates: http://localhost:$uport/api/updates/health  (API only; keys in .env)"
    fi
    exit 0
  fi
  sleep 2
done
echo "Services not healthy: ${services[*]}" >&2; exit 1
