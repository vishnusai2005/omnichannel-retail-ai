#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
test -f experiments/v6/locked.json
python -um evaluation.repeat evaluate --rescore >> experiments/v6/test.log
