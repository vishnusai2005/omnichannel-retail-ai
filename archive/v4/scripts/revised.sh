#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p experiments/v2 experiments/v4
if [ ! -f data/v2/manifest.json ];then python -um feature_engineering.enrich > experiments/v2/enrich.log;fi
if [ ! -f data/v4/manifest.json ];then POLARS_MAX_THREADS=3 python -um feature_engineering.profiles >experiments/v4/profiles.log; fi
python -m pytest -q tests/test_profiles.py tests/test_v2.py tests/test_data.py tests/test_integrity.py
python -um training.revised A-v3 B-v3 A-v3_gru B-v3_gru A-v4 B-v4 A-v5 B-v5 >> experiments/v4/training.log
python -m evaluation.repeat select > experiments/v4/models.log
chosen=$(python -c 'from common import read;print(read("experiments/v4/selection.json")["B"])')
real=$(python -c 'from common import read;print(read("experiments/v4/selection.json")["A"])')
python -um training.revised "${real}_gru" "${chosen}_gru" >> experiments/v4/control.log
python -um training.revised "${chosen}_inventory" "${chosen}_promo" "${chosen}_time" "${chosen}_behavior" "${chosen}_channel" "${chosen}_profiles" >> experiments/v4/ablation.log
python -um evaluation.repeat freeze >> experiments/v4/validation.log
python -um evaluation.repeat evaluate >> experiments/v4/test.log
