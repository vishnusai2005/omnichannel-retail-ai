#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p .local experiments reports checkpoints data/{processed,features,simulated} docs frontend/public
test -d .venv || uv venv --python 3.12
uv pip install -r requirements.lock
(cd frontend && npm ci --no-audit --no-fund && npm run build)
if [ -z "${DATABASE_URL:-}" ];then bash scripts/db.sh;fi
