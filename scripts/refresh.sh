#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
source .venv/bin/activate
python -m evaluation.details
python -m evaluation.outcomes
python -m evaluation.cases
python -m evaluation.figures
python -m evaluation.publish
python -m evaluation.handbook
python -m evaluation.viva
node frontend/print.mjs
if test -s reports/refit.json; then
  python -m evaluation.refit_report
  node frontend/print.mjs updated
fi
if test -s reports/history.json; then
  python -m evaluation.history_report
  node frontend/print.mjs january
fi
(cd frontend && npm run build)
python -m training.track
