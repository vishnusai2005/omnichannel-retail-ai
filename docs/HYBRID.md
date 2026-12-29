# Next retail action on the REES46 marketplace

[Open the interactive report](hybrid-study.html) · [Read the five-page PDF](hybrid-study.pdf) · [All systems](../reports/hybrid.csv) · [Confidence thresholds](../reports/hybrid_coverage.csv) · [Counts and uncertainty](../reports/hybrid.json)

The benchmark covers 2,308,236 decisions on January 8–14, 2020. It asks which action appears next within seven days. The labels are View, Cart, Purchase and Inactive, in that order. Inactive means no later recorded core event during follow-up. Tracking gaps can look like inactivity. All four classes use recorded online behavior. This experiment makes no claims about app, website or store switching.

## First audit and frozen reference

The eight original modules remain unchanged. The V4 modules live alongside them so the archived V3 checkpoint remains usable with its original feature definitions and hashes.

| Audited component | What the original study does |
| --- | --- |
| [V3 model](../models/revised.py) | Run E uses 149,020 parameters. The token array is B × 8 × 35 with five categorical slots and 30 numeric slots. The model masks unavailable fields, including channel, store inventory and promotion fields. A 24-wide encoder uses one pre-normalized block, two attention heads and a 64-wide GELU feed-forward layer. The last representation joins 30 masked numeric fields, 16 context values and a three-way current-action indicator. Output is B × 4. |
| [Decision inputs](../feature_engineering/v3_study.py) | Left-padded prefixes end at the current action. The 16 context fields describe visit activity, same-item activity, previous-month shopper behavior and product/category response rates. The batch loader restores exact unsigned product indices before float32 conversion. The selected V3 uses 1 + product ID modulo 4,096. |
| [Original priors](../feature_engineering/v3_prior.py) | Previous-month histories come from data/history/{month}/prior{shard}.parquet. Item and category responses use completed one-hour windows. Historical inputs precede each monthly boundary. |
| [V3 fitting](../training/v3_study.py) | Six days supply 2,004,963 decisions. The selected E checkpoint is epoch four, AdamW, batch size 4,096, one-cycle schedule, peak rate 0.005, dropout 0.07 and inverse-frequency exponent 0.61. |
| [V3 scoring](../evaluation/v3_study.py) | E uses December offsets per current action. The archive stores original logits and chosen classes, follow-up targets, day, stage, cold status and shopper partition. This study reconstructs V3 from those frozen predictions. |
| [V3 sensitivity](../evaluation/v3_reliance.py) | The original check permutes each context family within current action on odd December shards. |
| [Audit](../scripts/audit_v3.py) and [tests](../tests/test_v3_study.py) | The audit independently recounts all qualifying outcomes and rebuilds sampled histories using strict prefixes. The tests cover hashes, model dimensions, time boundaries, score reconstruction and checkpoint replay on a January shard. |

The original V3 uses November 13–14, November 22–23 and December 13–14 for training. The raw October and November files were available under the local Downloads archive. November is also stored in `data/processed/nov/bucket={k}/*.parquet`. December and January use `data/{month}/replay/data/processed/{month}/raw{k}.parquet`. V3 uses previous-month histories including October. V4 uses November 1 as its development lookback boundary and December 1 as its January lookback boundary. The January cold-start definition exactly matches the 581,144 decisions in V3. It means no earlier activity in this history window, which can include repeat shoppers last seen before December.

All months use UTC. We keep the first event of each core action type per shopper per UTC day. The anchor itself is known when making a forecast. We remove every other record at that second from the prefix. The first event in source order at the next strictly later timestamp provides the target if its timestamp is no more than seven days later. The full follow-up for January ends on January 21. The test labels, current action, time, follow-up end and ordering are checked against the frozen cache. The new audit also verifies the event's source row. Historical observations can include earlier events in the test week as they become visible. Historical targets are never used to update the model during testing.

## New study design

| Purpose | Decisions | Time boundary |
| --- | ---: | --- |
| Mature training priors | 5,610,836 | November 1–16, with all follow-up completed before November 24 |
| V4 and LightGBM training | 6,698,263 | November 24–December 14, inclusive, with follow-up through December 21 |
| Refreshed priors | 15,069,987 | November 1–December 14, frozen before December 22 for both validation and test |
| Calibration | 475,884 | December 22–23, even shopper partitions |
| Selection | 475,339 | December 22–23, odd shopper partitions |
| Frozen comparison | 2,308,236 | January 8–14, all 64 partitions |

The longer training window changes both data and model capacity versus V3. The experiment cannot isolate the causal effect of increasing Transformer size. The prior benchmark was already known. A genuinely new time period is needed before treating these estimates as prospective.

### Features and inputs

- [Temporal inputs](../feature_engineering/v4_study.py) include session length and event count so far, smoothed view velocity per minute, log gaps to three earlier events, log gap ratio, cyclical time of day and weekday, the mean and median of earlier visit intervals, and the share of visits followed by a return within seven days among visits with mature follow-up. A session changes with the observed session ID or a gap over 30 minutes.
- Intent features include prior views of the same product or category during the session, distinct products viewed in that category, price relative to historical view mean and category median, time since cart or purchase, and prior action patterns. Price ratios are capped at 100. Missing ratios use a sentinel, and category median availability has its own indicator.
- [Target summaries](../feature_engineering/v4_prior.py) group fully mature decisions by exact product, brand and category. Each rate is (successes + m × global rate) / (eligible cases + m). The smoothing strengths are 32 for view to cart, 16 for cart to purchase, and 48 for inactivity and view to inactivity. Volume and the historical median category price are separate inputs. Unseen groups fall back to the corresponding global rate. Brand identity uses a stable hash. No shopper or session identifier goes into a trained model.
- Each decision has 80 tabular fields, described in [the input manifest](../experiments/v4_hybrid/development-inputs.json). LightGBM consumes that table. The neural branch passes category and brand via token embeddings, zeros those two numeric positions and uses a training-only scaler. Each packed sequence has at most 32 tokens with eight fields per token. The first six encode action, two product indices, category, brand and price band. The last two encode log gap and log age in thousandths. Padding is masked. Attention can read the whole observed prefix.
- [Transformer V4](../models/v4_hybrid.py) has 2,218,196 parameters, three 128-wide pre-normalized blocks, four heads, 256-wide GELU feed-forward layers, dropout 0.10 and learned positions. It projects continuous time alongside event embeddings. The two product tables each have 65,536 entries. A low word and mixed high word recover every audited product code. Components are still shared, and category and brand hashes can collide. The reference to 429,019 in earlier notes concerns forecast rows affected by half-precision product rounding. It does not count distinct products.
- [Neural training](../training/v4_neural.py) uses seed 3041. Two pilots used the same 104,889 training decisions and four validation partitions. The two-stage head estimates activity with BCE and the conditional action with cross-entropy on active rows. It multiplies activity probability by the three conditional probabilities, with the complement reserved for inactivity. The other pilot uses four logits and weighted focal loss with gamma 1.75. The pilot winner received the full training run. The two-stage variant was evaluated only in the pilot. This limited screen does not establish which loss would win after longer training.
- The full pass uses AdamW, a peak rate of 0.0012, 4% warmup then cosine decay, weight decay 0.02, BF16 on Apple MPS and gradient norm clipping at 1. Batch sizes are 1,024 up to length 12 and 512 for longer prefixes. Class weights scale with inverse count raised to 0.28 and have weighted mean one. Training losses during updates and losses evaluated with the final fixed model are distinct.
- [LightGBM](../training/v4_gbdt.py) uses 63 leaves, maximum depth 10, learning rate 0.10 and multiclass log loss. Early stopping used the odd December partitions with patience 18. The training log includes the complete validation curve.

### Selection and safeguards

[Calibration](../evaluation/v4_policy.py) fits temperatures by negative log likelihood per current action. For hybrid predictions it temperature-scales each model before blending. Two coordinate passes search V4 shares of 0 to 1 in increments of 0.1 and positive action-specific class multipliers. The objective is accuracy + macro F1 − 2 × max(0, 0.31 − cart recall). A final monotone correction enforces the 31% recall floor only on calibration. The December selection partitions identify the preferred system. They were reused for pilot choice, early stopping and system selection. They are development data.

[The lock](../experiments/v4_hybrid/locked.json) records the chosen system, fitted temperatures, blend shares, multipliers, model files and hashes before January inference. Selection is by December performance. The hybrid edged LightGBM by 0.0000056 on the December selection objective. This is effectively a tie. See [December measurements](../reports/hybrid_december.csv) for both partitions, including multiclass Brier scores and log losses. [The evaluator](../evaluation/v4_study.py) reads the frozen predictions without dropping any case for the primary metrics. It resamples the same 64 shopper partitions 2,000 times for paired intervals. These intervals reflect within-week sampling variability. They exclude training-seed and calendar variation.

The exploratory confidence grid uses the calibrated probability assigned to the action the rule actually picked. The decision multiplier itself is excluded from confidence. Frozen V3 uses the raw softmax probability of its chosen action. An equal numeric cutoff can retain very different populations. Macro scores average all four classes equally with zero for undefined class scores. An empty subset is unscored. Cart recall on the retained subset can hide missed carts among deferred forecasts. The dashboard also displays the share of all true carts correctly retained. The [pointwise uncertainty intervals](../reports/hybrid_uncertainty.csv) use 2,000 resamples of 64 shopper groups. They cover sampling noise within one week and do not adjust for scanning 24 settings. Thresholds are descriptive and must be validated on a fresh period before use.

### Verify the release

Use Python 3.12. The offline HTML runs without a server. From an extracted copy, NumPy is sufficient for the independent check below. It verifies the original locks and reconstructs every decision from saved scores, including all threshold and group counts.

```bash
python scripts/verify_hybrid.py
```

The release omits raw clickstreams, individual identifiers and the multi-gigabyte model input cache. The anonymous prediction arrays are included for research verification. They include labels, group information and scores. Keep them local. Use the PDF and aggregate tables for routine sharing.

In the prepared research project, install `requirements-v4.txt` into `.venv`. LightGBM also requires OpenMP on the training Mac. Preserve the original V3 study, including its earlier history and monthly shard caches. Run the full data and prediction checks from the project root.

```bash
source .venv/bin/activate
python -m scripts.audit_v3 nov dec jan
python -m scripts.audit_v4
python -m scripts.audit_v4 test
python -m pytest -q tests/test_v3_study.py tests/test_v4_hybrid.py
```

To retrain from scratch, use a separate prepared project copy with the V3 study intact and only `plan.md` under `experiments/v4_hybrid`. Run `bash scripts/run_v4.sh`. The scripts protect the completed run from accidental replacement. Model fitting can differ across hardware. For an existing completed run, use the following commands to refresh the supporting checks and reports. The PDF and browser checks use the project's frontend dependencies and local Chrome.

```bash
python -m evaluation.v4_december
python -m evaluation.v4_intervals
python -m evaluation.v4_diagnostics loss
python -m evaluation.v4_diagnostics shuffle
python -m evaluation.v4_diagnostics matched
python -m evaluation.v4_report
node frontend/print.mjs hybrid-study
(cd frontend && npm run build)
node frontend/check-hybrid.mjs
python scripts/verify_hybrid.py
```

The historical replay assumes an event is usable at its recorded timestamp. The source lacks separate ingestion times, so the audits cannot verify real-time availability or the effects of late-arriving data. All business recommendations require a prospective validation window and a controlled test of intervention costs.
