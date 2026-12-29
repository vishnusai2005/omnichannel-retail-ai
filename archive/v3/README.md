# Context-Aware Omnichannel Retail Customer Journey Prediction Using Deep Learning

B.Tech AI & ML · Mohan Babu University · Section B1, Batch 4

[Dashboard](http://127.0.0.1:8765/) · [Swagger](http://127.0.0.1:8765/docs) · [Presentation with notes](http://127.0.0.1:8765/presentation.html) · [Report](docs/report.pdf) · [IEEE-style draft](docs/paper.pdf) · [Viva](docs/VIVA.md) · [Résumé](docs/RESUME.md)

## Start here

The local installation includes a Python environment, built UI, model files and a private PostgreSQL 17 instance. On the original Mac, run these commands to start or restart the app.

```bash
cd "/Users/vydhyamvishnusai/Documents/Codex/2026-12-18/new-chat-4/outputs/omnichannel-retail-ai"
bash scripts/restart.sh
```

Leave the terminal running. Use Ctrl+C to stop that web server. Stop the project database separately with `bash scripts/db.sh stop`. The database listens on a private Unix socket. The web app listens on localhost. It has no login and is for local research only.

For a presentation, open Journeys. Search for **d260edb7b1cf** and select that customer. In Explanations review the signed contributions. In What-if lab enable nearby availability, pickup and eligibility, set 20 units and 30% discount, then compare. The store probability should move from about 14.3% to 31.9%. Saving a scenario changes the local demo only. Restore original before repeating the demonstration. Open Model results for test metrics. In the presentation use left and right arrows and N for notes.

## What ran

| Stage | Result |
|---|---|
| Source | November 2019 only, 67,501,979 records, 3,696,117 customers, 190,662 products |
| Session analysis | 13,776,050 distinct source ID hashes and 14,120,575 reconstructed visits |
| Cohorts | 1,378,697 train, 727,175 validation and 595,747 test decisions |
| Computing | Apple M2, 8 CPU cores, 8 GPU cores, 8 GB unified memory, Java 21, Python 3.12 |
| Training | 44 additional full passes. The logged training and validation durations sum to 429.2 and 167.2 seconds respectively. Concurrent runs overlap. |
| Application | 768 pseudonymous eight-event histories in PostgreSQL. Full-population analytics come from saved reports. |
| Validation | All cohort checks, PyTorch reloads, backend tests and Chrome desktop and mobile layout checks passed |

A decision is the first occurrence of each observed action per customer per UTC day on eligible dates. All events remain available for history and outcomes. The cohorts reserve seven follow-up days each. Only the application gallery and the 256-example attribution summary use bounded subsets. See [methodology](docs/METHODOLOGY.md).

| Model | Observed accuracy | Action F1 | Adjusted action F1 | Simulated channel F1 | Switch AP | Switch F1 | Online-to-store F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority | 0.7358 | 0.2119 | 0.2119 | 0.2055 | 0.3473 | 0.4766 | 0.1957 |
| Markov | 0.7358 | 0.2119 | 0.3276 | 0.6588 | 0.3473 | 0.4766 | 0.1957 |
| Logistic regression | 0.6347 | 0.4501 | 0.4636 | 0.6316 | 0.4075 | 0.4770 | 0.3571 |
| Original GRU | 0.6966 | 0.4750 | 0.4703 | 0.6450 | 0.3990 | 0.4766 | 0.3568 |
| Order only | 0.7011 | 0.3787 | 0.4465 | 0.2193 | 0.3593 | 0.4766 | 0.1957 |
| Original Transformer | 0.6926 | 0.4701 | 0.4619 | 0.6480 | 0.4000 | 0.4766 | 0.3610 |
| Matched GRU | 0.7066 | 0.4588 | 0.4718 | 0.6588 | 0.4158 | 0.4805 | 0.3653 |
| Revised Transformer | 0.7104 | 0.4547 | 0.4753 | 0.6588 | 0.4154 | 0.4806 | 0.3653 |

**The improvements depend on the decision rule.** With the highest-probability label, revised action accuracy improved from 69.26% to 71.04%. Purchase F1 rose from 0.5085 to 0.5288. Inactivity F1 fell from 0.3553 to 0.2672, and standard macro F1 declined. The original GRU led standard action macro F1. Under the separate validation-adjusted rule applied to every model, the revised Transformer scored 0.4753 versus 0.4619 for the original Transformer. The dashboard shows both decisions.

B uses simulated channels, stock and promotions. The revised model tied Markov and the matched GRU on channel macro F1. Switch average precision improved but the matched GRU was marginally higher. The F1-optimal validation cutoff flagged 75.0% of active cases. The app instead uses the validation balanced-accuracy cutoff of 0.31 for its switch flag, giving 39.0% precision and 52.4% recall. This still produces substantial false positives. No pilot or outreach is justified from simulation alone.

This is a repeat assessment of the same November test dates. The baseline checkpoints were preserved. New fits include two candidate configurations per experiment, a matched GRU per experiment and five B ablations. Selection, temperature scaling, optional offsets and switch thresholds used validation data. See [locked rules](experiments/v2/locked.json), [paired intervals](reports/intervals.json) and [metrics](reports/metrics.json). The full local folder preserves the prior study under archive/v1.

## Project map

| Directory | Contents |
|---|---|
| spark_jobs, feature_engineering | Explicit schema, UTC ordering, streamed feature builder and simulator |
| data/processed/nov | 64 customer partitions of compressed Parquet, about 1.1 GiB |
| data/features, data/simulated, data/v2 | Aligned decision prefixes, targets, audit shards and gallery. About 1.8 GiB combined |
| models, training | PyTorch architectures, batch stream, Optuna search, resume logic and local MLflow import |
| checkpoints | Selected A-v3.pt and B-v3.pt, trained baselines, ablations, auxiliary probe and per-epoch resume states |
| experiments | Raw logs, epoch JSON, MLflow SQLite store, run IDs and artifacts |
| evaluation, reports | Evaluation scripts, metrics.json, comparison.csv, audit.json, parquet.json, intervals.json, selection.json, explanation.json and 30 current figures |
| database, backend | Schema, indexed batch loading, scenario overrides, FastAPI and Captum |
| frontend | React, TypeScript, Tailwind, Recharts, Vite, browser and PDF checks |
| docs | Report, paper, web and PDF slides, four Graphviz diagrams with SVG exports, viva notes and résumé |
| tests, scripts | Integrity, masking and endpoint tests plus local setup and restart commands |

[System](docs/system.svg) · [Data flow](docs/data.svg) · [Model](docs/model.svg) · [Database](docs/database.svg) · [Metrics CSV](reports/comparison.csv) · [Progress log](PROJECT_STATUS.md)

## Verify and resume

From this directory, with the app running, use the following commands.

```bash
source .venv/bin/activate
python -m pytest -q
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

The revised script resumes from complete epochs, verifies the saved validation settings and scores the test decisions again. Refresh regenerates the report, figures, MLflow entries and site. The original training program is still available through scripts/train.sh. Use a new clean study directory for a change to data, settings or code. Existing validation policy files are keyed by checkpoint digest. To resume all research stages, run `bash scripts/research.sh`. A failed epoch restarts at its beginning. Training states contain optimizer objects and must come from a trusted local run. The original CSV remains untouched. Set CSV to the full path of 2019-Nov.csv if it moves.

## A separate installation

On Apple Silicon use uv, Node 22 with npm, Java 21 and Chrome. In a separate copy run `bash scripts/setup.sh` and `bash scripts/serve.sh`. The source bundle includes the small private demo gallery and fitted weights. It excludes the environment, raw CSV, full analytical shards, PostgreSQL cluster and MLflow database. Do not publish the gallery or data. PostgreSQL runs from a project-local ARM64 npm package. On other platforms supply DATABASE_URL using a dedicated PostgreSQL database and the SQLAlchemy postgresql+psycopg driver. For CPU training use DEVICE=cpu.

For a genuinely fresh experiment, copy only source, requirements, scripts, docs/*.svg, frontend sources and tests into a new directory without reports, checkpoints, data or experiments. Run setup, research and serve there, in that order. Allow at least 15 GiB of free working space beyond the CSV. The published narrative describes the original run. Review numerical prose and tables against the new JSON before using the academic documents for another run. The diagram sources are editable DOT files. To regenerate them install @viz-js/viz@3.32.0 under .local and run `node scripts/diagrams.mjs`.

MLflow records are imported from actual training logs by `python -m training.track`. The bundled lightweight package supports a programmatic local catalog. Query experiments/mlflow.db with SQLite or use the MLflow client with tracking URI sqlite:///experiments/mlflow.db. No hosted tracking service is required.

Optional container deployment uses the included Dockerfile and Compose configuration. Create a project-specific random password and run the commands below on a Docker host. This configuration packages inference, with the gallery mounted read-only. Docker was unavailable on the original Mac, so the container build and startup remain unverified.

```bash
export POSTGRES_PASSWORD="$(openssl rand -hex 24)"
docker compose up --build
```

The source file belongs to the user. Verify redistributability and attribution before submitting code or data publicly. Review the draft with the project guide and confirm the university’s authorship and disclosure rules.
