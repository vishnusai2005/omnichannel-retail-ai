#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p experiments/v2 experiments/v4 experiments/v6
if [ ! -f data/v2/manifest.json ];then python -um feature_engineering.enrich > experiments/v2/enrich.log;fi
if [ ! -f data/v4/manifest.json ];then POLARS_MAX_THREADS=3 python -um feature_engineering.profiles >experiments/v4/profiles.log; fi
if [ ! -f data/v6/manifest.json ];then POLARS_MAX_THREADS=3 python -um feature_engineering.recency >experiments/v6/features.log;fi
python -m pytest -q tests/test_profiles.py tests/test_v2.py tests/test_data.py tests/test_integrity.py tests/test_recency.py
if [ ! -f checkpoints/B-v4_gru.pt ];then
  python -um training.revised A-v3 B-v3 A-v3_gru B-v3_gru A-v4 B-v4 A-v4_gru B-v4_gru >>experiments/v6/historical.log
fi
python -um training.revised A-v6 A-v7 A-v8 >> experiments/v6/train.log
python -m evaluation.repeat select > experiments/v6/models.log
chosen=$(python -c 'from common import read;print(read("experiments/v6/selection.json")["A"][2:])')
python -um training.combine "$chosen" >>experiments/v6/pool.log
python -um training.revised "A-${chosen}_gru" "A-${chosen}_identity" "A-${chosen}_time" "A-${chosen}_behavior" "A-${chosen}_profiles" >>experiments/v6/control.log
python -um training.combine "$chosen" >>experiments/v6/pool.log
python -um evaluation.repeat freeze >>experiments/v6/validation.log
python -um evaluation.repeat evaluate >>experiments/v6/test.log
