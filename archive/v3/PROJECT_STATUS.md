# Revised study complete

The local API and dashboard serve A-v3 and B-v3. Restart with bash scripts/restart.sh from this directory. The previous report, slides, paper and demo package remain under archive/v1.

## Verified results

- All 64 partitions and all 1,378,697 training examples per epoch passed alignment and time-window checks. The separate feature tests change future events and the current six-hour product block.
- Retrained two candidate configurations per experiment, two matched GRUs and five variants. Forty-four passes completed. The A checkpoint comes from epoch 2 and B from epoch 4. Checkpoints are in checkpoints/A-v3.pt and checkpoints/B-v3.pt.
- Locked validation rules and SHA-256 digests are in experiments/v2/locked.json. All 21 comparisons used fresh predictions from saved weights. Every model used the same 595,747 decisions. Channel evaluation covered 487,375 active examples.
- Observed accuracy increased to 71.04% and standard macro F1 fell to 0.4547. With validation offsets applied consistently, macro F1 improved from 0.4619 to 0.4753. General simulated switch F1 rose from 0.4766 to 0.4806. Its paired 95% difference interval was +0.0030 to +0.0050.
- The dashboard distinguishes calibrated probability, the secondary action rule, and three switch operating points. The app uses 0.31 as its balanced switch cutoff. High false-positive rates and the absence of observed channel data preclude a real-world deployment claim.
- Updated the report, IEEE-style draft, presentation, charts, CSV, methodology, viva notes and résumé. PostgreSQL serves the aligned new context. MLflow stores 21 entries in the November repeat study experiment.
- Fixed a Captum error for inactive graph inputs by holding channel and stock controls fixed in A. All 11 tests and the browser checks passed, including both explanation paths and agreement with the saved checkpoints.

## Limits

This repeats a previously inspected test period. An independent test on a future month remains outside the supplied dataset. The native deployment is verified. The optional Docker deployment has not been tested. No training or evaluation is pending.

## Earlier study and development log

The entries below document the original run and subsequent work in chronological order.

# Completion report

The November pipeline, training, evaluation and native deployment are complete. The dashboard runs at http://127.0.0.1:8765/ and Swagger at http://127.0.0.1:8765/docs. Restart from this directory with bash scripts/restart.sh.

## Verified work

- Processed 67,501,979 records for 3,696,117 customers. All passed validity checks. Line count, Parquet metadata and feature totals agree.
- Used all 1,378,697 eligible training decisions. The validation and test sets contain 727,175 and 595,747. The first action of each type per customer per eligible UTC day defines the decision population.
- Verified split windows on every example, perturbation of a future target, masking and isolation of simulated fields.
- Completed two Optuna trials, 13 learned model variants and four frequency baselines. Evaluated an additional frozen switching probe. Saved all checkpoints and verified reloads. The 27 training passes took 170.5 seconds plus 66.4 seconds of epoch validation on M2 MPS.
- Observed action macro F1 reached 0.4750 with a GRU, 0.4701 with context, 0.3787 with event order and 0.2119 with Markov. Simulated channel macro F1 reached 0.6588 with Markov and 0.6480 with context.
- Completed five ablations, calibration and 2,000 paired bootstrap draws. Saved 25 charts, Captum local and aggregated explanations and a measured what-if example.
- Connected 768 demonstration journeys to PostgreSQL. Verified 17 MLflow runs, FastAPI routes, desktop and mobile dashboard navigation, probability agreement and reversible stock and offer changes. All five pytest groups passed.
- Delivered the report, IEEE-style draft, 11-slide presentation, diagrams, methodology, viva guide and résumé wording. See README.md for the project map and exact commands.

## Limitations and next steps

No model fits or test evaluations are pending. Docker was unavailable locally. The supplied container path still needs a Docker-host build test. The short observation period, sole seed and simulated channel mechanism limit generalisation. The general switching rule flags almost all active examples. Real store validation needs linked channel and stock data. No outreach was sent.

## Troubleshooting history

The original private PostgreSQL socket path exceeded the macOS limit. A short private directory resolved it. The initial diagram module path and MLflow experiment-creation call failed. The corrected module import generated four SVGs and the corrected local tracking call registered 17 runs. Chart animation briefly hid calibration points. The revised browser test checks both lines and their markers. Native restart, training resume and reuse of saved evaluations passed.

## Historical progress log

# November project log
- Read both identical abstract copies and ML resume. Confirmed schema, November endpoints, M2 8 GB, Java 21, Python 3.12, Torch MPS tensor and PostgreSQL 17.
- Resolved the macOS 103-byte socket limit with a private temporary directory.
- Current: install Spark and ingest all November rows. Then validate, train, evaluate and serve. No checkpoints yet.
- Eligibility declared before fitting: first of each event type per customer and UTC day. Anchor days 1–5, 13–14 and 22–23. All intervening events available for history and labels.

## Pipeline
- Spark 4.0.1 with Java 21 and a 1550 MB local driver. CSV parsed, shuffle sorting in progress.
- Unit test passed for the exact seven-day boundary, censored observations, inactivity and future action perturbation.
- MPS synthetic speed test passed for GRU and Transformer. Real fit logs will be in experiments/training.log.

- trial0 epoch 1, 1,378,697 training anchors, validation score 0.52025. Best weights at checkpoints/trial0.pt.

- trial1 epoch 1, 1,378,697 training anchors, validation score 0.52523. Best weights at checkpoints/trial1.pt.

- B-full epoch 2, 1,378,697 training anchors, validation score 0.53669. Best weights at checkpoints/B-full.pt.

- B-order epoch 1, 1,378,697 training anchors, validation score 0.26841. Best weights at checkpoints/B-order.pt.

- B-order epoch 2, 1,378,697 training anchors, validation score 0.27171. Best weights at checkpoints/B-order.pt.

- B-gru epoch 1, 1,378,697 training anchors, validation score 0.51934. Best weights at checkpoints/B-gru.pt.

- B-gru epoch 2, 1,378,697 training anchors, validation score 0.53024. Best weights at checkpoints/B-gru.pt.

- B-linear epoch 1, 1,378,697 training anchors, validation score 0.49300. Best weights at checkpoints/B-linear.pt.

- B-linear epoch 2, 1,378,697 training anchors, validation score 0.49191. Best weights at checkpoints/B-linear.pt.

- B-no_inventory epoch 1, 1,378,697 training anchors, validation score 0.52733. Best weights at checkpoints/B-no_inventory.pt.

- B-no_inventory epoch 2, 1,378,697 training anchors, validation score 0.53613. Best weights at checkpoints/B-no_inventory.pt.

- B-no_promo epoch 1, 1,378,697 training anchors, validation score 0.52386. Best weights at checkpoints/B-no_promo.pt.

- B-no_promo epoch 2, 1,378,697 training anchors, validation score 0.53342. Best weights at checkpoints/B-no_promo.pt.

- B-no_time epoch 1, 1,378,697 training anchors, validation score 0.51415. Best weights at checkpoints/B-no_time.pt.

- B-no_time epoch 2, 1,378,697 training anchors, validation score 0.51782. Best weights at checkpoints/B-no_time.pt.

- B-no_behavior epoch 1, 1,378,697 training anchors, validation score 0.51338. Best weights at checkpoints/B-no_behavior.pt.

- B-no_behavior epoch 2, 1,378,697 training anchors, validation score 0.52097. Best weights at checkpoints/B-no_behavior.pt.

- B-no_channel epoch 1, 1,378,697 training anchors, validation score 0.34090. Best weights at checkpoints/B-no_channel.pt.

- B-no_channel epoch 2, 1,378,697 training anchors, validation score 0.33592. Best weights at checkpoints/B-no_channel.pt.

- A-full epoch 1, 1,378,697 training anchors, validation score 0.37433. Best weights at checkpoints/A-full.pt.

- A-full epoch 2, 1,378,697 training anchors, validation score 0.39493. Best weights at checkpoints/A-full.pt.

- A-order epoch 1, 1,378,697 training anchors, validation score 0.33555. Best weights at checkpoints/A-order.pt.

- A-order epoch 2, 1,378,697 training anchors, validation score 0.31445. Best weights at checkpoints/A-order.pt.

- A-gru epoch 1, 1,378,697 training anchors, validation score 0.38822. Best weights at checkpoints/A-gru.pt.

- A-gru epoch 2, 1,378,697 training anchors, validation score 0.40818. Best weights at checkpoints/A-gru.pt.

- A-linear epoch 1, 1,378,697 training anchors, validation score 0.33505. Best weights at checkpoints/A-linear.pt.

- A-linear epoch 2, 1,378,697 training anchors, validation score 0.34789. Best weights at checkpoints/A-linear.pt.

## Second study
Original outputs preserved under archive/v1. Building strictly historical customer and item features. Selection uses November 13–14 validation only. No changes to any split, eligibility rule or generator. Original November 22–23 results have been seen so comparisons on those dates are repeat evaluations.

The two validation searches selected A-v3 at epoch 2 and B-v3 at epoch 4. The experiment compares five saved baseline families, the original Transformer and a matched GRU trained with the same new inputs. All learned candidates have four complete epochs. Twelve original model policies were fitted from validation logits. The last feature-removal runs and full evaluation are logged in experiments/v2.
