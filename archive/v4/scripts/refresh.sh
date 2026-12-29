#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
python -m evaluation.details
python -m evaluation.outcomes
python -m evaluation.figures
python -m evaluation.publish
python -m evaluation.handbook
node frontend/print.mjs
(cd frontend && npm run build)
python -m training.track
