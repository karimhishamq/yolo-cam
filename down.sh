#!/usr/bin/env bash
# stops everything (the company profile is included so the trainer is removed too); volumes are kept
set -euo pipefail
cd "$(dirname "$0")"
docker compose --profile company down
