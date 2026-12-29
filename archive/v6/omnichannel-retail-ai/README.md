# Context-Aware Omnichannel Retail Customer Journey Prediction Using Deep Learning

B.Tech AI & ML · Mohan Babu University · Section B1, Batch 4

[Dashboard](http://127.0.0.1:8765/) · [Swagger](http://127.0.0.1:8765/docs) · [Presentation with notes](http://127.0.0.1:8765/presentation.html) · [Report](docs/report.pdf) · [IEEE-style draft](docs/paper.pdf) · [Viva](docs/VIVA.md) · [Résumé](docs/RESUME.md)

## Start here

The local installation includes a Python environment, built UI, model files and a private PostgreSQL 17 instance. On the original Mac, double-click **Start Journey Lab.command** to open the dashboard. To restart the server from Terminal, use the commands below.

```bash
cd "/Users/vydhyamvishnusai/Documents/Codex/2026-12-18/new-chat-4/outputs/omnichannel-retail-ai"
bash scripts/restart.sh
```

Leave the terminal running. Use Ctrl+C to stop that web server. Stop the project database separately with `bash scripts/db.sh stop`. The database listens on a private Unix socket. The web app listens on localhost. It has no login and is for local research only.

Open **Journeys** and try shopper **d260edb7b1cf**. The eight events on the left are the history the model saw. Read the forecast and open **Compare earlier forecasts**. Then choose **See what happened**. The follow-up comes from a separate lookup. Only the action comes from the event log. In **Explanations**, choose **Next action** or **Store visit** in simulated mode to see what influenced each forecast.

To explore the simulation, open **What-if lab**, choose **Pickup with 30% off** and select **Compare predictions**. For the example above, the estimated store probability goes from 14.9% to 33.9% if the shopper returns. Restoring the original snapshot undoes any saved change. The study scores remain fixed.

## What changed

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

The original and previous studies used these November test dates. Model selection and thresholds used validation records. A later month would be needed for independent confirmation. The [evaluation rules](experiments/v6/locked.json), [paired intervals](reports/intervals.json) and [group results](reports/slices.json) document the comparison. Prior outputs remain in archive/v1, archive/v3 and archive/v4 on the original Mac.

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

For a genuinely fresh experiment, copy only source, requirements, scripts, docs/*.svg, frontend sources and tests into a new directory without reports, checkpoints, data or experiments. Run setup, research and serve there, in that order. Allow at least 15 GiB of free working space beyond the CSV. The published narrative describes the original run. Review numerical prose and tables against the new JSON before using the academic documents for another run. The diagram sources are editable DOT files. To regenerate them install @viz-js/viz@3.32.0 under .local and run `node scripts/diagrams.mjs`.

MLflow records are imported from actual training logs by `python -m training.track`. The bundled lightweight package supports a programmatic local catalog. Query experiments/mlflow.db with SQLite or use the MLflow client with tracking URI sqlite:///experiments/mlflow.db. No hosted tracking service is required.

Optional container deployment uses the included Dockerfile and Compose configuration. Create a project-specific random password and run the commands below on a Docker host. This configuration packages inference, with the gallery mounted read-only. The Compose configuration passed validation. The Docker daemon was unavailable for the container build and startup. Stop the native server before using the same port in Docker.

```bash
export POSTGRES_PASSWORD="$(openssl rand -hex 24)"
docker compose up --build
```

The source file belongs to the user. Verify redistributability and attribution before submitting code or data publicly. Review the draft with the project guide and confirm the university’s authorship and disclosure rules.
