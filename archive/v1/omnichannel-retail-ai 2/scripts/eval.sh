#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
test -f experiments/complete.json
python -um evaluation.run >> experiments/evaluation.log 2>&1
