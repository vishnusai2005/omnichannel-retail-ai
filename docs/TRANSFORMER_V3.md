# Transformer V3 | Seven-day next action

Open **Open results.html** in the study ZIP or [the offline dashboard](transformer-v3.html) in the docs folder. The dashboard works without a server and includes two CSV downloads. [The PDF](transformer-v3.pdf) contains the same test results and methodology. The project’s original marketplace action checkpoint remains unchanged.

## Selected model

Use `experiments/v3_study/refit-E.pt` together with `experiments/v3_study/locked.json`. The lock records the exact training code hashes, the fourth epoch, the input schema, class weights, and the selected decision rule. All runs use the Transformer V3 action branch in `models/revised.py`, with 149,020 parameters. The original V3 weights are retained as a reference for the identical January test cases. Run B is a separate tuning result with the same architecture. No combination of weights or predictions is used.

The input is eight observed events ending at the decision, left-padded with zeros. The 35 fields use the V3 layout in `common.py`. Only unmasked fields enter the network. The 16 context values follow `feature_engineering/v3_study.py`. Use the unrounded product indices when forming float32 tensors. Do not send a customer ID as an input.

In a project copy, call `scripts.predict_v3.predict_action(tokens, context)` with arrays shaped (N, 8, 35) and (N, 16). It returns raw logits, raw class predictions and the selected predictions. A prediction of 0, 1, 2 or 3 represents View, Cart, Purchase or Inactive respectively. For the selected decision, add the locked offsets for the last observed action to the logits and select the highest result. Use raw logits for cross-entropy. These scores are unsuitable as calibrated probabilities for customer interventions without additional validation.

## Evidence

- `reports/transformer_v3.csv` contains aggregate, class, time and context results. The four rows for each sample form its confusion matrix. Precision, recall and F1 are macro averages. Missing class predictions receive zero. The weighted training loss and unweighted cross-entropy use natural logarithms.
- `reports/v3_training.csv` records raw and adjusted validation metrics for each epoch. Online training loss aggregates weighted losses during updates. The performance summary recomputes both losses with the selected weights fixed and dropout off.
- `experiments/v3_study/predictions.npz` contains test targets, logits, predictions, day, prior activity indicator, stage and a group index for paired resampling. It omits customer identifiers and event streams. The held-out score can be reconstructed directly from this file.
- `experiments/v3_study/plan.md` records the frozen protocol. Even-numbered customer shards in December supplied the score adjustments. Odd-numbered shards supplied validation for epoch and rule selection. A label at the same second as the anchor was excluded from the primary target. The file-order sensitivity analysis preserves the original next-record convention.
- The V3 implementation uses full attention over the available prefix. The visible window ends at the decision and includes no later tokens. A padding mask excludes empty positions. Features derived from the previous month’s one-hour responses use only decisions more than an hour before the month boundary.

## Verification and retraining

The ZIP includes the frozen results, the V3 study code and both full-run checkpoints. The existing project contains the prepared marketplace data. The ZIP omits the raw logs and the multi-gigabyte feature cache. Use Python 3.12 and the recorded package versions. Training used Apple MPS, so independent fits may differ on other hardware.

To check the saved weights and recompute the test metrics without the large input files, run the following commands from the study directory with the Python dependencies installed.

```bash
python -m pytest -q tests/test_v3_study.py -k 'architecture or prefix or reconstruct'
```

For a full audit in the original research project run `python -m pytest -q tests/test_v3_study.py`. To reproduce the study from scratch, use a separate prepared project copy with only the plan retained under `experiments/v3_study` and run `bash scripts/fit_v3.sh`. The script needs the original marketplace November shards, December and January replay shards, six-hour item totals under each month’s v2 directory, previous-month histories from October through December and the original V3 checkpoint. The print step uses the project’s local Playwright installation with Chrome. Review the interpretation after any new fit. A new confirmatory evaluation should reserve different dates.
