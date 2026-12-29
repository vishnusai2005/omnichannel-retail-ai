#!/bin/bash
# Render from the frozen study. The optional diagnostics use development data only.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then source .venv/bin/activate;fi
export POLARS_MAX_THREADS=2 OMP_NUM_THREADS=2
test -s experiments/v4_hybrid/locked.json
test -s reports/hybrid.json
if [ ! -s experiments/v4_hybrid/development-loss.json ];then python -um evaluation.v4_diagnostics loss;fi
if [ ! -s experiments/v4_hybrid/december-shuffle.json ];then python -um evaluation.v4_diagnostics shuffle;fi
if [ ! -s experiments/v4_hybrid/matched-shuffle.json ];then python -um evaluation.v4_diagnostics matched;fi
python -m evaluation.v4_december
python -m evaluation.v4_intervals
python scripts/verify_hybrid.py
python -m evaluation.v4_report
node frontend/print.mjs hybrid-study
(cd frontend && npm run build)
node frontend/check-hybrid.mjs
