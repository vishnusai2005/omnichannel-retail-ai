#!/bin/bash
set -eu
cd "$(dirname "$0")"
url="http://127.0.0.1:${PORT:-8765}"
ready() {
  curl -fsS --max-time 2 "$url/openapi.json" 2>/dev/null | grep -q '"title":"Journey Lab"'
}
if ready; then
  open "$url/"
  exit
fi
if [ ! -x .venv/bin/python ] || [ ! -f frontend/dist/index.html ]; then
  echo 'This copy needs setup first. See the installation section of README.md.'
  exit 1
fi
(
  for i in {1..60}; do
    if ready; then open "$url/"; exit; fi
    sleep 1
  done
) &
exec bash scripts/serve.sh
