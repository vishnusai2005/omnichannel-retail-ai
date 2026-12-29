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
# Fit original frequency tables without running any test predictions.
python -c 'from evaluation.run import baseline; [baseline(e+"-"+v) for e in "AB" for v in ("majority","markov")]'
bash scripts/revised.sh
bash scripts/transfer.sh
python -m evaluation.details
python -m evaluation.outcomes
python -m evaluation.figures
python -m evaluation.publish
python -m evaluation.handbook
python -m evaluation.viva
python -m training.track
node frontend/print.mjs
(cd frontend && npm run build)
