# Current study

The dashboard uses checkpoints/A-v6.pt and checkpoints/B-v6.pt. Start it with `bash scripts/restart.sh`. Prior releases are preserved under archive.

## Training record

All 64 customer partitions passed alignment checks. During preprocessing we corrected a cutoff that truncated recent history on the last test date. SHA-256 verification confirmed identical training and validation tensors for all 128 files. A direct recount test initially indexed only the first validation date. We corrected the test to use both dates in the stored order.

The M2 GPU completed 32 full passes of 1,378,697 training decisions. Summed training time was 474.3 seconds with another 188.9 seconds for validation. Three candidates, a matched GRU and four action ablations have saved weights. Each channel fit uses 1,157,279 active training decisions aggregated by current channel and available context. The CPU spent 3.0 seconds fitting and saving the channel combinations, excluding aggregation. Three additional removals test stock, promotions and starting channel.

The validation settings and SHA-256 checkpoint digests are in experiments/v6/locked.json. The previous results are available in archive/v4. Accuracy reached 70.99% against v3’s 71.04%. Standard action macro F1 reached 0.4991 against v4’s 0.4961.

## Evaluation

All 31 comparisons use the same decisions in the same order. Overall action F1 changed from 0.4961 to 0.4991. Simulated switch average precision went from 0.4158 to 0.4087. See reports/comparison.csv for every model. The 95% interval for the change in switch F1 against v4 is [+0.00001, +0.00054]. The switch flag is a simulation. The same dates have been scored in prior studies.

## Verification

Run `python -m pytest -q`, `python -m scripts.verify` and `(cd frontend && node check.mjs)` from the project environment. Local deployment is the tested path. The Docker runtime has not been tested in this release.

### Release audit

The original GRU lacks the new summary inputs. Its latency check initially used the wrong input width. We fixed the legacy input path and resumed the unchanged run. The original decisions and scores matched the previous run. Test discovery was limited to the active tests directory after the archived copy produced duplicate module names.

All 23 tests passed. The test client emitted one dependency deprecation warning. Reload checks verified all 31 model files against the frozen hashes. Independent scikit-learn calculations reproduced F1 from the saved predictions. The live dashboard returned the same model metrics, CSV, slides and PDFs as the files on disk. Chrome exercised the desktop and mobile views, historical forecast comparisons, outcome lookup, both attribution targets, reversible simulations, and results tabs.

### Remaining goal

The new action model was correct 422,900 times in 595,747 decisions. It needed 319 more correct predictions to exceed 71.04%. Removing ID bands and their associated rates raised accuracy to 71.76% but lowered standard macro F1 to 0.4743. That model did not pass both criteria. At the 0.23 switch cutoff the new model raised 6,014 fewer false alerts than v4 while missing 1,807 more true switches. The dashboard's balanced rule gave switch F1 of 0.4395 against 0.4506 for v4.

A new month is needed to independently validate further model changes. Real switching performance requires observed channel records. The demonstration uses the November simulation.
