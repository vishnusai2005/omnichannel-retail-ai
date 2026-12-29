# Current study

## January 8–14 benchmark · Transformer V4 and LightGBM

[Interactive results](docs/hybrid-study.html) · [Five-page report](docs/hybrid-study.pdf) · [All model scores](reports/hybrid.csv) · [Coverage by confidence](reports/hybrid_coverage.csv) · [Methods and reproduction](docs/HYBRID.md)

The four systems use the same 2,308,236 January decisions and seven-day follow-up. V4 and LightGBM trained on 21 consecutive days. The reference keeps the archived V3 checkpoint and six training days. The January comparison covers observed online actions. The channel demo and other January studies use different definitions and remain separate.

## Frozen Transformer V3

[Offline dashboard](docs/transformer-v3.html) · [Report](docs/transformer-v3.pdf) · [Checkpoint guide](docs/TRANSFORMER_V3.md) · [Class scores](reports/transformer_v3.csv)

The selected V3 checkpoint is run E, epoch 4, with its December decision rule. The January 8–14 test covers 2,308,236 forecasts with 70.61% accuracy, 55.43% macro precision, 52.87% macro recall and 53.48% macro F1. Both research targets remain unmet. Unweighted cross-entropy at the selected weights was 0.6957 for training and 0.7327 for validation. These estimates apply only to the specified January window. The V3 dashboard runs offline and uses no other architecture.

## Previous project dashboard

The dashboard uses checkpoints/A-v6.pt and checkpoints/B-v6.pt. Start it with `bash scripts/restart.sh`. Prior releases are preserved under archive.

## Independent stores

See [the dashboard](http://127.0.0.1:8765/#stores), [the report](docs/retail.pdf) and [all class scores](reports/retail.csv). The retrained Context Transformer reached 59.00% accuracy and 47.23% macro F1 on the cosmetics store. The obfuscated Google sample yielded 60.43% and 39.37%. Both missed the joint 90% target. The models are separate from the marketplace demo. The two source archives are stored locally under data/ga4 and data/cosmetics. See README.md for the source links, timing policy, test dates and replication instructions.

## January study

The new study uses earlier months as development data. The two checkpoints, calibration choices and model definition are in `experiments/history` and `training/history.py`. Neither new checkpoint replaces the individual forecast demo. Run `bash scripts/history.sh` in a research copy with the required original data and saved checkpoints. See the [January study](docs/january.pdf), [complete results](reports/history.csv) and [collection checklist](docs/history/retail_signals.csv). The time checks are in `tests/test_history.py` and `scripts/check_history_prefixes.py`. The download and replay require several gigabytes of storage.

The January holdout covered 685,827 decisions. The expanded model reached 71.00% accuracy, 53.61% macro F1 and 32.58% Cart F1. Neither target cleared 90%. The extra features raised macro F1 over the matched control by 1.47 points. The paired interval for accuracy included zero. All 33 tests passed. The January study was checked in desktop and mobile layouts. We confirmed 3,000 sampled feature rows against truncated histories and independently reconstructed all January labels.

## Earlier studies

### December follow-up

The frozen action model now has a separate cart review score. See reports/transfer.json for 12 action models and the new rule in each month. December cart F1 rose from 0.2493 to 0.2970 while overall accuracy fell from 69.83% to 69.21%. The rule misses most repeat cart additions. Only observed actions were evaluated in December. The November channel study remains a simulation.

All 951,223 December targets passed a separate recount against sorted source shards. The November replay matched the archived predictions of all 12 observed-action models exactly. The first November export failed on a floating-point JSON type. We fixed serialisation and repeated the frozen evaluation. See scripts/verify_transfer.py for the independent checks.

## November training record

All 64 customer partitions passed alignment checks. During preprocessing we corrected a cutoff that truncated recent history on the last test date. SHA-256 verification confirmed identical training and validation tensors for all 128 files. A direct recount test initially indexed only the first validation date. We corrected the test to use both dates in the stored order.

The M2 GPU completed 32 full passes of 1,378,697 training decisions. Summed training time was 474.3 seconds with another 188.9 seconds for validation. Three candidates, a matched GRU and four action ablations have saved weights. Each channel fit uses 1,157,279 active training decisions aggregated by current channel and available context. The CPU spent 3.0 seconds fitting and saving the channel combinations, excluding aggregation. Three additional removals test stock, promotions and starting channel.

The validation settings and SHA-256 checkpoint digests are in experiments/v6/locked.json. The previous results are available in archive/v4. Accuracy reached 70.99% against v3’s 71.04%. Standard action macro F1 reached 0.4991 against v4’s 0.4961.

## Evaluation

All 31 comparisons use the same decisions in the same order. Overall action F1 changed from 0.4961 to 0.4991. Simulated switch average precision went from 0.4158 to 0.4087. See reports/comparison.csv for every model. The 95% interval for the change in switch F1 against v4 is [+0.00001, +0.00054]. The switch flag is a simulation. The same dates have been scored in prior studies.

## Verification

Run `python -m pytest -q`, `python -m scripts.verify` and `(cd frontend && node check.mjs)` from the project environment. Local deployment is the tested path. The Docker runtime has not been tested in this release.

### Release checks

All 28 tests passed, including validation-logit provenance and observed-versus-simulated invariance. The test client emitted a Starlette dependency deprecation warning. Separate scikit-learn checks reproduced the stored predictions’ F1 scores for both windows and all 31 original November evaluations. The browser checks covered desktop, mobile, the three explanation targets, case outcomes, the cart review tab and reversible scenarios. The served PDFs and the original comparison CSV matched their local copies. Chrome generated 21 report pages, three paper pages and 18 slides. The printed content fit within each page. The prior release and its verification record are preserved under archive/v6.
