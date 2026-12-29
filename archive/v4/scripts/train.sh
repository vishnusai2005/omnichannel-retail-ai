#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
test -f reports/audit.json
python -um training.run >> experiments/training.log 2>&1
