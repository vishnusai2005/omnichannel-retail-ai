#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then source .venv/bin/activate;fi
export POLARS_MAX_THREADS=3 OMP_NUM_THREADS=3
if [ ! -f experiments/v4_hybrid/locked.json ];then
  python -um evaluation.v4_freeze
fi
python -m pytest -q tests/test_v4_hybrid.py -k 'not january_reproduction'
bash scripts/guard_v4.sh calibration &
guardpid=$!
if [ ! -f experiments/v4_hybrid/test-inputs.json ];then
  python -um feature_engineering.v4_study test
fi
python -um scripts.audit_v4 test
wait "$guardpid"
python -um evaluation.v4_study tree
python -um evaluation.v4_study net
python -um evaluation.v4_study report
python -m pytest -q tests/test_v4_hybrid.py
bash scripts/guard_v4.sh final
