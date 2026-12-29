#!/bin/bash
# Reproduce the two retail studies using the published source archives.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
export POLARS_MAX_THREADS=3
export LC_TIME=C
mkdir -p data/ga4 data/cosmetics experiments/retail
get_retail_source() {
  local dest="data/$1/events.zip"
  local url="https://api.kaggle.com/v1/datasets/download/$2"
  local expected="$3"
  if [ ! -s "$dest" ]; then
    curl -fLsS --retry 3 "$url" -o "$dest.part"
    printf '%s  %s\n' "$expected" "$dest.part" | shasum -a 256 -c -
    mv "$dest.part" "$dest"
  fi
  printf '%s  %s\n' "$expected" "$dest" | shasum -a 256 -c -
}
get_retail_source ga4 hashiromer/ga4-merchandise-store-flattened-bigquery 52e3b49255c562528c37c317c971129b7145c3abfb7358af183d889e72626ac6
get_retail_source cosmetics mkechinov/ecommerce-events-history-in-cosmetics-shop 9e6412743b279180e025d0d4491033dc693867ae92a7851264ea2dbbf5568922
if [ "${1:-}" = "--verify-sources" ]; then exit 0; fi
for store in ga4 cosmetics; do
  python -um feature_engineering.retail_import "$store"
  if [ ! -s "data/retail/$store/features.json" ]; then
    python -um feature_engineering.retail "$store"
  fi
done
python -um scripts.verify_retail ga4 cosmetics
if [ ! -s experiments/retail/locked.json ]; then
  python -um training.retail | tee experiments/retail/training.log
fi
python -um evaluation.retail | tee experiments/retail/evaluation.log
python -m evaluation.retail_availability
python -m pytest -q tests/test_retail.py
python -m evaluation.retail_report
node frontend/print.mjs retail
