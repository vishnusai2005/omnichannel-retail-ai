#!/bin/bash
# Start in the prepared marketplace project with the original V3 weights and input shards.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
if [ -f experiments/v3_study/locked.json ]; then
    echo "A completed study exists. Use a new study copy to fit from scratch." >&2
    exit 1
fi
export POLARS_MAX_THREADS=3
mkdir -p experiments/v3_study data/v3_study reports docs frontend/public
python -um feature_engineering.v3_prior nov dec
python -um feature_engineering.v3_study nov dec
python -um scripts.audit_v3 nov dec
python -um training.v3_study
bash scripts/score_v3.sh
python -um evaluation.v3_reliance
python -m pytest -q tests/test_v3_study.py
python -m evaluation.v3_report
node frontend/print.mjs transformer-v3
