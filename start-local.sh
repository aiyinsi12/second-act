#!/bin/zsh
set -euo pipefail

project_root="$(cd "$(dirname "$0")" && pwd)"
cd "$project_root"

export ACTFRIST_MODE=local
export PYTHONPATH="$project_root/backend"

exec "$project_root/.venv/bin/python" -m uvicorn \
  actfrist.main:app \
  --host 127.0.0.1 \
  --port 8765
