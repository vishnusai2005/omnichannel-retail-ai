#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p .local experiments reports checkpoints data/{processed,features,simulated} docs frontend/public
source .venv/bin/activate
bash scripts/ingest.sh
bash scripts/features.sh
python -m evaluation.audit
python -m pytest -q tests/test_data.py tests/test_integrity.py
bash scripts/train.sh
bash scripts/eval.sh
python -m evaluation.auxiliary
python -m evaluation.uncertainty
python -m evaluation.figures
python -m evaluation.publish
python -m training.track
node frontend/print.mjs
