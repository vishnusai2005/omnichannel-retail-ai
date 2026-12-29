#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
test -f data/processed/nov/_SUCCESS
POLARS_MAX_THREADS=3 python -um feature_engineering.build > experiments/features.log 2>&1
