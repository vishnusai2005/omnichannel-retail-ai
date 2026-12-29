#!/bin/bash
# Start from the original November features and the completed December replication.
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p data/jan experiments/history
export POLARS_MAX_THREADS=3
python -m feature_engineering.prior_month nov dec jan
python -m feature_engineering.history nov dec
test -s experiments/history/lock.json || python -um training.history
python -um evaluation.history_diagnostics
python -um scripts.get_january
gzip -t data/jan/2020-Jan.csv.gz
python -um feature_engineering.january
python -um feature_engineering.history jan
python -m scripts.check_history_prefixes nov dec jan
python -um evaluation.history
python -m pytest -q tests/test_history.py
python -m evaluation.history_report
node frontend/print.mjs january
