#!/bin/bash
# Start from the prepared marketplace project. Do not overwrite a finished benchmark.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then source .venv/bin/activate;fi
export POLARS_MAX_THREADS=3 OMP_NUM_THREADS=3
test ! -f experiments/v4_hybrid/locked.json
mkdir -p data/v4_hybrid experiments/v4_hybrid
bash scripts/guard_v4.sh before
python -um feature_engineering.v4_source
python -um feature_engineering.v4_prior
python -um feature_engineering.v4_study
python -um training.v4_common
python -um scripts.audit_v4
bash scripts/guard_v4.sh features
python -um training.v4_neural pilot
python -um evaluation.v4_policy
bash scripts/guard_v4.sh architecture
python -um training.v4_neural full
python -um training.v4_gbdt
bash scripts/guard_v4.sh models
bash scripts/evaluate_v4.sh
bash scripts/render_v4.sh
