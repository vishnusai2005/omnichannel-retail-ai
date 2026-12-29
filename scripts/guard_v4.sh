#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export POLARS_MAX_THREADS=2
mkdir -p experiments/v4_hybrid
log="experiments/v4_hybrid/guard-$1.log"
{
 date -u
 shasum -a 256 experiments/v3_study/{locked.json,predictions.npz,refit-E.pt}
 python -um scripts.audit_v3 nov dec jan
 python -m pytest -q tests/test_v3_study.py
 date -u
} > "$log" 2>&1
tail -4 "$log"
