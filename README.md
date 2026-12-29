# Context-Aware Omnichannel Retail Customer Journey Prediction Using Deep Learning

B.Tech AI & ML · Mohan Babu University · Section B1, Batch 4

[Dashboard](http://127.0.0.1:8765/) · [Swagger](http://127.0.0.1:8765/docs) · [Presentation with notes](http://127.0.0.1:8765/presentation.html) · [Updated report](docs/updated.pdf) · [Original report](docs/report.pdf) · [IEEE-style draft](docs/paper.pdf) · [Viva](docs/VIVA.md) · [Résumé](docs/RESUME.md)

## Datasets

Download the Transformer V4 hybrid dataset ZIP from the [Google Drive folder](https://drive.google.com/drive/folders/12UsxIpcyyTJZrLWJMsbmn3RB81QOfElG?usp=sharing).

## January 8–14 benchmark · Transformer V4 and LightGBM

[Interactive results](docs/hybrid-study.html) · [Five-page report](docs/hybrid-study.pdf) · [All model scores](reports/hybrid.csv) · [Coverage by confidence](reports/hybrid_coverage.csv) · [Methods and reproduction](docs/HYBRID.md)

The four systems use the same 2,308,236 January decisions and seven-day follow-up. V4 and LightGBM trained on 21 consecutive days. The reference keeps the archived V3 checkpoint and six training days. The January comparison covers observed online actions. The channel demo and other January studies use different definitions and remain separate.

## Transformer V3 · seven-day next action

[Offline dashboard](docs/transformer-v3.html) · [PDF report](docs/transformer-v3.pdf) · [Test and class scores](reports/transformer_v3.csv) · [Training history](reports/v3_training.csv) · [Inference and verification](docs/TRANSFORMER_V3.md)

This is the frozen V3-only study. The selected weights are in `experiments/v3_study/refit-E.pt`. Always pair them with `experiments/v3_study/locked.json` for the selected decision rule. The independent experiments below predate this study and are archived for reproducibility. Their test populations and prediction rules differ.

## Independent store tests

[Compare the stores](http://127.0.0.1:8765/#stores) · [Research report](docs/retail.pdf) · [Class results with confusion counts](reports/retail.csv) · [Forecast and validation plan](experiments/retail/plan.md) · [Frozen model choices](experiments/retail/locked.json)

We trained the existing four-class Context Transformer separately on two public sources. We also trained an identical control with the added interactions masked. Each comparison uses all eligible forecasts on later dates. The primary rule adds class offsets learned on the validation period.

| Test period | Decisions | Core accuracy | With context | Core macro F1 | With context | Cart F1 with context |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cosmetics · Feb 1–21, 2020 | 523,325 | 58.94% | 59.00% | 47.05% | 47.23% | 57.04% |
| Google · Jan 1–23, 2021 | 19,345 | 49.06% | 60.43% | 26.95% | 39.37% | 24.05% |

Neither model cleared both 90% targets. The extra features reduced adjusted Cart F1 by 0.24 points at the cosmetics retailer and 1.47 points in the Google sample. This is a separate study from the original marketplace. The Journeys gallery and channel simulation retain their existing models. The new models forecast online actions only.

- [REES46 cosmetics shop](https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-cosmetics-shop) provides 20,692,840 events, including 3,979,679 cart removals. The basket proxy counts additions minus removals since purchase and clips negative values to zero. It cannot establish exact basket contents.
- [Google’s sample](https://developers.google.com/analytics/bigquery/web-ecommerce-demo-dataset) is obfuscated and can contain inconsistent records. The [flattened download](https://www.kaggle.com/datasets/hashiromer/ga4-merchandise-store-flattened-bigquery) provides 4,295,584 events including searches, engagement, selections and checkout steps. It lacks individual item identifiers. We did not link shoppers between sources.
- [Timing audit](reports/retail_availability.json) and [input shuffles](reports/retail_diagnostics.json) use validation records. In 84 of 124 Google validation purchases, the first recorded checkout, shipping or payment step occurred after the forecast. Those later steps cannot be features. The [data collection checklist](docs/history/retail_signals.csv) describes earlier information to collect.

### Reproducing the two-store study

The project uses Python 3.12, the dependencies in `requirements.lock`, the frontend dependencies in `frontend/package-lock.json` and local Chrome for PDF output. The original run used Apple MPS. Repeated fits can vary across devices. Store logs, temporary arrays and row-level predictions stay out of the demonstration ZIP.

1. From a research copy run `bash scripts/retail.sh --verify-sources` to download missing archives into `data/ga4` and `data/cosmetics` and compare their SHA-256 hashes. A changed archive stops the run. Keep the original archives for exact replication.
2. Run `bash scripts/retail.sh` in that copy to prepare the data, reconstruct targets and replay sampled histories. If `experiments/retail/locked.json` exists the script scores its saved weights. To fit from scratch, start with a separate copy containing only `plan.md` in `experiments/retail`. Keep the published study intact. The training log, selected epochs and offsets are saved before scoring. The narrative in the report describes the published run and should be reviewed after an independent fit.
3. Check `reports/retail.json` for all estimates and `reports/retail.csv` for each class. Each model has four rows per store. Accuracy and macro F1 repeat on those rows. The four rightmost columns form the confusion matrix, with actual classes down the rows. Raw scores use argmax. Majority and Markov have one fixed rule each.
4. With the local site running, use `cd frontend && node check-retail.mjs` to compare desktop and mobile displays against the exported scores and verify downloads.

Each eligible forecast follows the first event of its type per shopper per UTC day. We included only the current event and earlier history. The target is the first core event at a strictly later timestamp within seven days or Inactive. File position breaks ties between labels at the next timestamp. We report other timing conventions separately. A seven-day gap or longer separates each pair of forecast periods. IDs group histories and uncertainty estimates. They are excluded from the model inputs. The logs lack receipt timestamps, so this is an event-time replay and cannot validate late data delivery.

## January holdout

[January results](http://127.0.0.1:8765/#january) · [January research note](docs/january.pdf) · [Model scores and confusion counts](reports/history.csv) · [Signals to collect](docs/history/README.md)

This experiment supersedes the earlier comparisons for estimating performance on a new month. November and December are now development data. We retrained two models from scratch and selected their operating rules in December. The original demonstration and the November/December studies remain available. Applying the January checkpoint to the November gallery would mix development examples with evaluation, so the gallery continues to use its original weights.

The frozen study design and files are in `experiments/history`. See [the protocol](experiments/history/plan.md), [checkpoint and source hashes](experiments/history/lock.json) and [feature definitions](feature_engineering/history.py). The input catalog is in `reports/history_features.json`. A locally installed research copy with the earlier monthly data, features and original checkpoints can run `bash scripts/history.sh`. Preserve the locked study. Use a fresh copy without prior history-run outputs for a new training run. Inputs include the October file in `~/Downloads/archive 2` and the [January REES46 archive](https://data.rees46.com/datasets/marketplace/2020-Jan.csv.gz). The demonstration ZIP excludes event data, arrays and virtual environments.

## Retraining study

Open [Model results → Retraining](http://127.0.0.1:8765/#retraining). The adjusted Transformer is the primary research result. The original weights remain active for individual predictions and explanations. See the [design](experiments/refit/plan.md), [locked choices](experiments/refit/lock.json) and [class results](reports/refit.csv). The older 93% / 89% sensitivity analysis in reports/targets.md is separate from this 90% / 90% study.

The original project has both months of features. In a fresh research copy with those features, run `python -m training.refit` once before scoring. The archived lock prevents replacing a completed run. To repeat scoring with saved weights, run `python -m scripts.verify_transfer --mid --source`, `python -m evaluation.refit`, `python -m evaluation.refit_controls`, `python -m evaluation.refit_report` and `node frontend/print.mjs updated`. The portable demo includes the results and both refits but omits raw event data and feature arrays.

## Start here

The local installation includes a Python environment, built UI, model files and a private PostgreSQL 17 instance. On the original Mac, double-click **Start Journey Lab.command** to open the dashboard. To restart the server from Terminal, use the commands below.

```bash
cd "/Users/vydhyamvishnusai/Documents/Codex/2026-12-18/new-chat-4/outputs/omnichannel-retail-ai"
bash scripts/restart.sh
```

Leave the terminal running. Use Ctrl+C to stop that web server. Stop the project database separately with `bash scripts/db.sh stop`. The database listens on a private Unix socket. The web app listens on localhost. It has no login and is for local research only.

Open **Journeys** and try shopper **d260edb7b1cf**. The eight events on the left are the history the model saw. Read the forecast and open **Compare earlier forecasts**. Then choose **See what happened**. The follow-up comes from a separate lookup. Only the action comes from the event log. In **Explanations**, choose **Next action** or **Store visit** in simulated mode to see what influenced each forecast.

To explore the simulation, open **What-if lab**, choose **Pickup with 30% off** and select **Compare predictions**. For the example above, the estimated store probability goes from 14.9% to 33.9% if the shopper returns. Restoring the original snapshot undoes any saved change. The study scores remain fixed.

## Cart review and the December check

Open **Cart review** to compare the two dates in each month, inspect all four classes and follow three individual examples. The score uses the same action Transformer. Three simple curves fitted on November 13–14 rescale its cart output according to the last observed action. At 12.5% we flag an addition. Below it we choose the highest non-cart logit. The earlier adjusted action score uses a different rule.

| Observed decisions | Standard cart F1 | Review cart F1 | Standard accuracy | Review accuracy | Standard macro F1 | Review macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Nov 22–23 · 595,747 | 0.2543 | 0.2793 | 70.99% | 69.34% | 0.4991 | 0.4999 |
| Dec 22–23 · 951,223 | 0.2493 | 0.2970 | 69.83% | 69.21% | 0.5099 | 0.5186 |

Review caught 2,786 more carts in December with 150 fewer false alerts overall, but it found just 34 of 10,056 repeat additions. Keep the standard prediction visible. Check the [full comparison](reports/transfer.csv), [frozen rule](experiments/transfer/frozen.json) and [study notes](docs/METHODOLOGY.md). The three [Captum examples](reports/cases.json) include a false alert and a missed cart. The site displays their outcomes separately.

Run `bash scripts/transfer.sh` after preparing the November data to repeat the action study. The script verifies the archived December source, rebuilds missing features under data/dec/replay, checks the labels and reruns all observed-action models. The input is a 2.95 GB [December archive](https://data.rees46.com/datasets/marketplace/2019-Dec.csv.gz). Allow about 12 GB for the download and working data. The portable demo includes results and weights. It omits raw data and the full evaluation tensors.

## November architecture and training

A shopper who just opened a product page may behave differently from one who has already added it to a cart. The Transformer now has a separate classifier for each starting action. It looks at short gaps between events and recent responses to the same item, category or brand. A separate channel component estimates how often a shopper stays put and how pickup and discounts change the alternatives.

Accuracy reached 70.99% against v3’s 71.04%. Standard action macro F1 reached 0.4991 against v4’s 0.4961. The matched GRU reached 70.88% accuracy and 0.5032 macro F1. We tested a coarse grouping based on previously seen customer numbers. Without those bands and their associated group statistics, accuracy was 71.76% and macro F1 was 0.4743. This grouping could fail if customer numbers are random. See the [methodology](docs/METHODOLOGY.md) for the timing rules.

We used all 1,378,697 eligible examples in each training pass, followed by 727,175 validation decisions. The same 595,747 test decisions cover 22 and 23 November 2019. Of these, 487,375 have another event within a week. The original file contains 67,501,979 events for 3,696,117 customers and 190,662 products.

## How the models compare

The first three scores use observed actions. The other columns use simulated channels. Macro F1 weighs the classes equally. Adjusted F1 uses separate class offsets selected on validation data. Switch average precision (AP) measures how well a model ranks likely switches across cutoffs.

| Model | Accuracy | Action F1 | Adjusted F1 | Channel F1 | Switch AP | Switch F1 | Online to store F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority | 0.7358 | 0.2119 | 0.2119 | 0.2055 | 0.3473 | 0.4766 | 0.1957 |
| Markov chain | 0.7358 | 0.2119 | 0.3276 | 0.6588 | 0.3473 | 0.4766 | 0.1957 |
| Logistic regression | 0.6347 | 0.4501 | 0.4636 | 0.6316 | 0.4075 | 0.4770 | 0.3571 |
| Original GRU | 0.6966 | 0.4750 | 0.4703 | 0.6450 | 0.3990 | 0.4766 | 0.3568 |
| Event order only | 0.7011 | 0.3787 | 0.4465 | 0.2193 | 0.3593 | 0.4766 | 0.1957 |
| Original Transformer | 0.6926 | 0.4701 | 0.4619 | 0.6480 | 0.4000 | 0.4766 | 0.3610 |
| GRU v3 | 0.7066 | 0.4588 | 0.4718 | 0.6588 | 0.4158 | 0.4805 | 0.3653 |
| Transformer v3 | 0.7104 | 0.4547 | 0.4753 | 0.6588 | 0.4154 | 0.4806 | 0.3653 |
| GRU v4 | 0.6881 | 0.4949 | 0.4933 | 0.6588 | 0.4157 | 0.4808 | 0.3656 |
| Transformer v4 | 0.6799 | 0.4961 | 0.4935 | 0.6588 | 0.4158 | 0.4808 | 0.3656 |
| Matched GRU | 0.7088 | 0.5032 | 0.5064 | 0.6588 | 0.4087 | 0.4810 | 0.3652 |
| New Transformer | 0.7099 | 0.4991 | 0.4999 | 0.6588 | 0.4087 | 0.4810 | 0.3652 |

For observed actions, standard macro F1 changed by +0.0030 against the previous Transformer. Purchase F1 went from 0.5316 to 0.5339. Inactivity F1 went from 0.4083 to 0.3904. Switch F1 went from 0.4808 to 0.4810. The 95% interval for the change in switch F1 against v4 is [+0.00001, +0.00054].

The F1 rule flagged 78.2% of active examples. The app uses the balanced cutoff of 0.32, which flagged 39.0%. About 39.6% of those alerts were correct. A store visit is simulated and can mean browsing. There is no evidence here that contacting a shopper will change their decision.

The original and previous studies used these November test dates. Model selection and thresholds used validation records. We used a later December window only for evaluation. The [evaluation rules](experiments/v6/locked.json), [paired intervals](reports/intervals.json) and [group results](reports/slices.json) document the comparison. Prior outputs remain in archive/v1, archive/v3 archive/v4 and archive/v6 on the original Mac.

## Project map

| Directory | Contents |
|---|---|
| spark_jobs, feature_engineering | Explicit schema, UTC ordering, streamed feature builder and simulator |
| data/processed/nov | 64 customer partitions of compressed Parquet, about 1.1 GiB |
| data/features, data/simulated, data/v2, data/v4 and data/v6 | Aligned decision prefixes, targets, audit shards and gallery. Includes intermediate rolling counts |
| models, training | PyTorch architectures, batch stream, Optuna search, resume logic and local MLflow import |
| checkpoints | Selected A-v6.pt and B-v6.pt, trained baselines, ablations, auxiliary probe and per-epoch resume states |
| experiments | Epoch logs, MLflow records and the frozen evaluation rules in experiments/v6 |
| evaluation, reports | Evaluation scripts, metrics.json, comparison.csv, audit.json, parquet.json, intervals.json, selection.json, explanation.json and 41 current figures |
| database, backend | Schema, indexed batch loading, scenario overrides, FastAPI and Captum |
| frontend | React, TypeScript, Tailwind, Recharts, Vite, browser and PDF checks |
| docs | Report, paper, web and PDF slides, four Graphviz diagrams with SVG exports, viva notes and résumé |
| tests, scripts | Integrity, masking and endpoint tests plus local setup and restart commands |

[System](docs/system.svg) · [Data flow](docs/data.svg) · [Model](docs/model.svg) · [Database](docs/database.svg) · [Metrics CSV](reports/comparison.csv) · [Progress log](PROJECT_STATUS.md)

## Verify and resume

These checks use the full local research files and a running app. The demo ZIP supports the browser check and the two HTTP requests after setup.

```bash
source .venv/bin/activate
python -m pytest -q
python -m scripts.verify
python -m scripts.audit_release
python -m scripts.verify_transfer
(cd frontend && node check.mjs)
curl -s http://127.0.0.1:8765/health
curl -s -X POST http://127.0.0.1:8765/predict -H 'Content-Type: application/json' -d '{"id":"d260edb7b1cf","experiment":"B"}'
```

The browser test uses installed Chrome. It exercises local demo writes and restores the example. Run it in a clean demo session. The schema and payload examples for batch, explanation and counterfactual requests appear in Swagger.

```bash
bash scripts/revised.sh
bash scripts/refresh.sh
bash scripts/restart.sh
```

The revised script resumes training at epoch boundaries and reuses completed evaluations. To rerun inference on the same locked weights and rules, use `bash scripts/eval.sh`. Refresh regenerates the report, figures, MLflow entries and site. The original training program is still available through scripts/train.sh. Use a new clean study directory for a change to data, settings or code. Existing validation policy files are keyed by checkpoint digest. To resume all research stages, run `bash scripts/research.sh`. A failed epoch restarts at its beginning. Training states contain optimizer objects and must come from a trusted local run. The original CSV remains untouched. Set CSV to the full path of 2019-Nov.csv if it moves.

## A separate installation

On Apple Silicon use uv, Node 22 with npm, Java 21 and Chrome. In a separate copy run `bash scripts/setup.sh` and `bash scripts/serve.sh`. The source bundle includes the small private demo gallery and fitted weights. It excludes the environment, raw CSV, full analytical shards, PostgreSQL cluster and MLflow database. Do not publish the gallery or data. PostgreSQL runs from a project-local ARM64 npm package. On other platforms supply DATABASE_URL using a dedicated PostgreSQL database and the SQLAlchemy postgresql+psycopg driver. For CPU training use DEVICE=cpu.

To reproduce this release use the saved November checkpoints, the frozen cart rule and the specified source archives. A separate training study must freeze its own weights, validation scores and policy before looking at any later labels. The printed interpretation and regression tests describe this particular release. Keep its artifacts separate. The published narrative describes the original run. Review numerical prose and tables against the new JSON before using the academic documents for another run. The diagram sources are editable DOT files. To regenerate them install @viz-js/viz@3.32.0 under .local and run `node scripts/diagrams.mjs`.

MLflow records are imported from actual training logs by `python -m training.track`. The bundled lightweight package supports a programmatic local catalog. Query experiments/mlflow.db with SQLite or use the MLflow client with tracking URI sqlite:///experiments/mlflow.db. No hosted tracking service is required.

Optional container deployment uses the included Dockerfile and Compose configuration. Create a project-specific random password and run the commands below on a Docker host. This configuration packages inference, with the gallery mounted read-only. The Compose configuration passed validation. The Docker daemon was unavailable for the container build and startup. Stop the native server before using the same port in Docker.

```bash
export POSTGRES_PASSWORD="$(openssl rand -hex 24)"
docker compose up --build
```

The user supplied the November file. The [public dataset description](https://www.kaggle.com/mkechinov/ecommerce-behavior-data-from-multi-category-store) covers the later archive. Verify redistributability and attribution before submitting code or data publicly. Review the draft with the project guide and confirm the university’s authorship and disclosure rules.
