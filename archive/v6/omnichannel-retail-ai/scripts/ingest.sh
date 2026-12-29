#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
if [ -d data/processed/nov ] && [ ! -f data/processed/nov/_SUCCESS ];then
 mv data/processed/nov "data/processed/incomplete-$(date +%s)"
fi
test -f data/processed/nov/_SUCCESS || python -u spark_jobs/ingest.py "${CSV:-$HOME/Downloads/archive 2/2019-Nov.csv}" > experiments/spark.log 2>&1
