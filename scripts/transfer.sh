#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
mkdir -p data/dec experiments/transfer
test -s experiments/transfer/frozen.json || python -m evaluation.cart
f=data/dec/2019-Dec.csv.gz
if [ ! -s "$f" ]; then
    curl -fLsS -C - --retry 3 https://data.rees46.com/datasets/marketplace/2019-Dec.csv.gz -o "$f.part"
    mv "$f.part" "$f"
fi
shasum -a 256 -c experiments/transfer/dec.sha256
python -um feature_engineering.december
POLARS_MAX_THREADS=3 python -um scripts.verify_transfer --source
python -um evaluation.transfer
python -um scripts.verify_transfer --scores
python -m evaluation.cases
