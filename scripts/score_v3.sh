#!/bin/bash
# Models and rules are immutable at this point. No optimization runs in this script.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
export POLARS_MAX_THREADS=3
test -s experiments/v3_study/locked.json
test -s experiments/v3_study/audit-nov.json
test -s experiments/v3_study/audit-dec.json
python -um evaluation.v3_study development
python -um feature_engineering.v3_prior jan
python -um feature_engineering.v3_study jan
python -um scripts.audit_v3 jan
python -um evaluation.v3_study test
