# Current study

The dashboard uses checkpoints/A-v4.pt and checkpoints/B-v4.pt. Start it with `bash scripts/restart.sh`. Prior releases are preserved under archive.

## Training record

All 64 customer partitions passed time and row alignment checks. Added 24 historical features and a learned mixture of transition distributions. A Numba compilation error in the first preparation pass was fixed by explicitly converting boolean counts to integers.

The M2 GPU completed 48 passes over the full 1,378,697-row training cohort. Training took 426.4 seconds summed across epochs, plus 183.7 seconds for validation. Both candidates, matched GRUs and six feature-removal models have saved checkpoints. Per-epoch loss, timing and memory appear in experiments. Validation settings and checkpoint digests are in experiments/v4/locked.json.

## Evaluation

All 26 comparisons use the same decisions in the same order. Overall action F1 changed from 0.4547 to 0.4961. Simulated switch average precision went from 0.4154 to 0.4158. See reports/comparison.csv for every model. The switch flag is a simulation. The same dates have been scored in prior studies.

## Verification

Run `python -m pytest -q`, `python -m scripts.verify` and `(cd frontend && node check.mjs)` from the project environment. Local deployment is the tested path. Docker Compose configuration passed validation. The Docker daemon was unavailable to verify container startup.

## Release checks

The research run and local delivery are complete. All 17 tests passed. The FastAPI test client emitted one dependency deprecation warning. The browser check initially looked for the old ablation heading and a hidden option. We updated the selectors to match the visible heading and table. The final Chrome run covered the desktop and mobile layouts, the recorded outcome, both attribution targets, the reversible simulation, model comparisons, calibration and presentation navigation. It reported no page or request errors.

The 26 saved model files passed reload checks. An independent calculation with scikit-learn reproduced action, adjusted, channel and switch F1 from the saved decisions. The local server returned the same metrics, CSV, slides and PDFs as the files on disk. Run `python -m scripts.audit_release` to repeat those checks on the research installation.

## Interpretation and remaining work

Action accuracy fell from 71.04% to 67.99%. More purchases, cart additions and periods of inactivity were recognised, at the cost of more missed views. The switch F1 interval includes zero. The simulation cannot establish how well the model would predict real store visits. A new month, repeated seeds and genuine linked channel records are needed to test those conclusions independently.
