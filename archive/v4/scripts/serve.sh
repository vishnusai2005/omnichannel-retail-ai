#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
if [ -z "${DATABASE_URL:-}" ];then bash scripts/db.sh;fi
python -m database.store
mkdir -p .local
echo "$$" > .local/web.pid
exec python -m uvicorn backend.main:app --host 127.0.0.1 --port "${PORT:-8765}"
