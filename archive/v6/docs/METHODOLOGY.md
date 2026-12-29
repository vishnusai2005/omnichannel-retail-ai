# Protocol and reproducibility

## Source and target population

The sole input is the supplied 2019-Nov.csv. Read reports/audit.json for the complete distributions. The original session token has 13,776,050 distinct non-null 64-bit digests. Session reconstruction creates 14,120,575 customer visits. These are different measures. Session IDs can recur, and the reconstruction also splits gaps exceeding 1,800 seconds. Missing session tokens share the same missing marker within a user until the token changes or the gap rule applies. Session conversion measures any subsequent or earlier purchase in the same visit, regardless of product. Duplicate detection compares 64-bit hashes excluding the ordering index. Collisions are possible.

The unit is a stage-specific daily decision. After the first view of a UTC day, a second view can be the target but cannot generate a second view decision that day. A subsequent cart or purchase may start its own decision. This operational policy avoids alerting on every refresh. It changes the population and class mix. All 67,501,979 rows enter the stream. No random sampling is used for final training, validation or testing.

With midnight November 1 UTC as zero, use half-open day intervals [0,5), [12,14) and [21,23) for decisions. Follow-up ends strictly before days 12, 21 and 30 respectively. Sorting uses customer, UTC second, then monotonically increasing CSV position in the single source. A gap of exactly seven days qualifies. Absence of a recorded next event means inactivity only if full follow-up exists. Dates outside the decision windows can supply history and labels. History begins on November 1, so earlier behaviour is unknown. Users can occur in multiple cohorts.

## Storage and feature definitions

PySpark runs three local workers with a 1,550 MB driver heap. Each sorted customer shard is read in turn with Polars. Numba uses a rolling buffer and cumulative counters. PyArrow independently checks Parquet metadata and streams session digests. For each split, data/features/NN contains an N by 8 by 35 float16 array with all B-only fields zero, plus [action, decision second, outcome second] labels. Separate arrays under data/simulated contain the eight synthetic fields in the SIM order declared in feature_engineering/build.py and [next channel, current channel] labels. The small gallery.json files intentionally merge both for display. The serving layer uses a BLAKE2b pseudonym. Raw Parquet retains original pseudonymous IDs. Keep both private.

The canonical field order is common.FIELDS. Each token represents the state immediately after that event. Constant transforms avoid fitting on future data. The product, category and brand use 4,096, 512 and 1,024 hash or modulo buckets with separate embedding offsets. Collisions trade specificity for a bounded model. Missing brand maps to a fixed bucket. Price, elapsed gap, visit duration, counts and spend use scaled log1p. Hour is cyclic. Weekday, weekend, tenure and month progress represent time. Frequency counts include the current action. Conversion is purchases per event. Spend sums purchase-event prices without assuming item quantities. Abandonment counts completed cart visits without purchases divided by visits so far. Affinities and recent carts count matches among the prior seven events divided by seven. Relative price compares current price to the running mean, capped at four and divided by four. It is a price preference proxy, not a measured elasticity.

## Simulated context

PCG64 uses seed 5800 plus partition number. Distances are uniform integers 1–18 km at customer entry. Store ID equals one plus the source customer ID modulo 12. Stock exists with probability 0.72 and positive quantity is uniform from 1 to 20. Within 12 km an outlet is available with probability 0.90. Pickup requires nearby positive inventory and a 0.76 draw. An offer appears with probability 0.38 and gives 5–30% in five-point steps. Eligibility probability is 0.63. The web, app and store transition rule is on page 6 of the report. The maximum conditional store redraw probability is 0.71. Neither channel selection nor new context reads a future target. This is a stylised customer-event snapshot model, with no shared inventory ledger or stock depletion. A store-labelled view denotes hypothetical product browsing in a store. It does not prove a sale.

The extra gallery outlet uses a pseudonym-seeded random draw over 4–12 km and 0–12 units. It does not affect training. Local edits affect only the PostgreSQL scenarios table. The what-if engine keeps all history fixed, constrains pickup to available stock and re-runs the same weights. Scenarios can be outside the synthetic training distribution.

## Revised training and validation

The repeat study leaves the original November splits, action labels, channel draws and eligible rows unchanged. The original test results were known before development. This is a repeated benchmark. A future month with no prior analysis would be needed for independent confirmation. Neither weights nor operating points use the November 22–23 targets. The original and previous results are in archive/v1, archive/v3 and archive/v4.

### Additional history

The aligned files in data/v2 carry 16 extra values at the decision point. Twelve summarise events in the ongoing visit, earlier interactions with the same product, recent action and item recency. Each counter is read before it is incremented. Four describe item traffic, cart rate, purchase rate and price relative to prior prices across customers. For a decision in UTC six-hour block b, use only blocks [b−4, b). Early November histories truncate at midnight on November 1. The item statistics are rolling observed events, including earlier days of validation or testing when available at prediction time. They use no future target aggregates.

For n events, c carts, p purchases and total price s, the four transformations are log(1+n)/8, 6(c+1)/(n+20), 20(p+0.25)/(n+20) and the clipped log of (current price+1)(n+1)/(s+current price+n+1). Missing histories yield a neutral price ratio. Numeric cohort checks compare each anchor time, event identity and hashed product with its original row. Additional tests perturb later inputs and verify that the current block is excluded from product features. The 768 serving histories receive the same additional values in PostgreSQL journey_context.

### Earlier visit summaries

The files in data/v4 add 24 values per decision. Twelve summarise prior activity, including gaps between active dates, outcomes of earlier actions, item repetition over the previous 40 events and the size of the last visit. A prior action counts as an exit if no event followed within an hour. We update the shopper’s counts only when the next event arrives. No later event is needed to derive a feature for the current decision.

The remaining twelve values describe past responses to the same starting action for a product, category or brand. We pool across shoppers, including the current shopper when eligible. Each forecast looks back up to three complete UTC dates. We exclude the last hour of each source date so we can observe the full response window. For example, a forecast on November 23 can use a cart addition at 22:59 on November 22 and its first follow-up within the hour. A cart addition at 23:01 is excluded. These rolling summaries mirror a daily update in service. Model weights and decision rules stay fixed throughout testing.

For each grouping, n counts eligible earlier decisions. The model uses log(1+n)/10 and three smoothed rates. If c, p and e count immediate cart, purchase and no-return outcomes within one hour, the inputs are 4(c+0.5)/(n+10), 4(p+0.2)/(n+10) and (e+2)/(n+10). Those summaries describe historical activity. The target still covers seven days.

### Recent behaviour and first appearances

Version 6 adds 24 measures in data/v6. They bring the total to 64 summaries at each decision. A shopper’s first event in the file is always a decision. Therefore the largest customer number among decisions before a given second is also the largest seen in the event stream before that second. Let d be that maximum minus the current number, floored at zero. The inputs are a capped base-two log band for d+1 and three indicators for d below 100, 10,000 and 1,000,000. There is no exact customer number in the model. Tied timestamps cannot affect one another’s maximum.

The bands exploit the ordering of numbers in this particular file. They are a proxy, not verified registration dates. The first record uses an empty maximum. In a system with random identifiers these bands would lose their interpretation. We evaluate a removal that excludes the four bands and every associated group rate. It does not isolate the bands alone.

Eight further inputs describe the start of an observed history, prior activity that day, whether the last two events share a second, three short-gap indicators and two recent-cart indicators. The thresholds are approximate because the source gaps are stored on a reduced-precision log scale. A separate flag distinguishes missing prior history from a zero gap.

The final twelve inputs group decisions by starting action, item, category or brand and one of three audiences. The audiences are returning shoppers, first appearances with d below 10,000, and other first appearances. For each audience and item grouping the four transformations use the same formulas as v4. At four-hour block b, take only blocks b−7 through b−2 inclusive. For a prediction at 10:15 UTC on 22 November, this uses starting events from 04:00 on 21 November up to but excluding 04:00 on 22 November. Every associated response window has closed. When November starts there may be fewer than six blocks.

The source tables carry historical one-hour outcomes. The point-in-time join subtracts two cumulative counts within the same audience, action and item grouping. Only earlier windows can contribute. Earlier events on validation or test dates can become history for later decisions as they would in an online system. No seven-day label is fed back into the model. This is a rolling evaluation with fixed weights, not a single frozen snapshot of all features at the start of each period.

### Action and channel models

A width-24 Transformer reads up to eight events using two attention heads and a 64-unit feed-forward layer. A padding mask hides empty positions. The action, item, category and brand embeddings receive weights of 2, 0.04, 0.18 and 0.12. The normalised final representation, current numeric inputs, 64 summaries and current action enter GELU layers of widths 128 and 64. Three sets of four logits correspond to the three possible starting actions. We select the set for the observed action. Inactivity is an outcome only.

Experiment B keeps the observed encoder fixed and adds a separately fitted channel component. This avoids using synthetic labels to shape observed action predictions. The Transformer and matched GRU share this component and consequently return identical channel probabilities under the same simulated conditions. Comparing their channel scores cannot establish an architectural advantage.

We grouped all 1,157,279 active training transitions by starting channel, nearby positive stock, pickup, eligible discount level and destination. The counts are sufficient for the conditional likelihood. Starting with zero logits, L-BFGS fitted the channel model on CPU. Two sigmoid parameters estimate online and store persistence. If the model redraws a destination, a third sigmoid sets the website share of the online probability. A five-way softmax supplies the baseline store probability, additive effects for stock, pickup and scaled eligible discount, and unused probability mass. This keeps the sum below one. The design draws on the simulation structure, so it has an advantage in this controlled setting. No generator coefficients or random draws enter training. Store probabilities are conditional on another event within seven days.

### Selection and baseline fairness

We trained three candidates on all 1,378,697 decisions for four epochs each. AdamW used batches of 4,096, weight decay 0.015, gradient norm clipping at 1 and learning rates of 0.004, 0.003, 0.0015 and 0.0006. Initial seed 317 and shuffle seeds 303 through 306 were fixed. Each run omitted weekday, weekend, tenure and month progress.

| Candidate | View | Cart | Purchase | Inactive |
|---|---:|---:|---:|---:|
| v6 | 1 | 3.40 | 2.65 | 2.55 |
| v7 | 1 | 3.85 | 2.85 | 2.85 |
| v8 | 1 | 4.30 | 2.28 | 2.45 |

The selection score was validation macro F1 + 0.42 × accuracy − 1.5 × max(0, 0.742 − accuracy). The higher validation target allows a margin for differences between dates. This is a design choice and cannot guarantee a test accuracy. The rule selected v6 at epoch four. The criteria for the final comparison were accuracy above v3 and macro F1 at least as high as v4, using full-precision raw argmax metrics. We also report the requested rounded thresholds.

The matched GRU uses the same summaries, weights, optimiser, budget and selection rule. We trained four additional action encoders without timing, without behavioural aggregates, without the 48 summaries added after v3, or without the 16 ID-related measures. The timing variant removes explicit timing fields. Other activity statistics may still correlate with time. The behavioural variant retains some item and encounter indicators. Three channel removals refit the likelihood without inventory, offers or current channel. The evaluation still uses actual starting channel to determine whether a change occurred. Only the affected component needs refitting in each removal.

The original and earlier fitted models retain their weights and validation rules, checked by checkpoint digest. All 31 evaluations use the same ordered decisions. Each model is scored again from its saved weights. The original training budgets and inputs differ. The matched GRU provides the closest comparison. See experiments/v6/plan.md, selection.json and locked.json for the scoring protocol. Previous studies already reported this test period. The test is a repeat benchmark, and repeated selection on validation can overfit those dates.

### Probability and decision rules

The primary action comparison uses the maximum-probability class. A secondary rule fits three additive class offsets on validation logits by coordinate search, with the view offset fixed to zero. Two passes use grid spacings 0.10 and 0.05, each with 20 steps either side. We apply the same procedure to every model and report adjusted F1 separately. Probability bars, ECE, recommendations and explanations retain calibrated probabilities.

Average precision summarises the precision-recall curve without choosing a cutoff. Reported switch F1 uses validation F1 cutoffs from 0.05 through 0.95 in steps of 0.02. We also report 0.50 and the threshold that maximises validation balanced accuracy on a 0.01 grid. The app’s switch flag uses balanced accuracy. This is a decision policy, separate from the ranking model. A lower alert rate can cost recall. No threshold is a real offer policy.


Macro precision, recall and F1 average classes without weighting. Balanced accuracy equals macro recall. PR area uses one-vs-rest average precision. ROC area also uses one-vs-rest macro averaging. Brier sums squared probability errors per row, then averages. Top two uses the two largest class scores. Latency is a warmed 100-call mean on CPU, one example per call. Time for database, explanation and HTTP work is excluded. Test throughput includes streaming. Temperature minimises validation NLL between 0.3 and 5 for each learned head. Frequency baselines use their native probabilities. Switch thresholds maximise validation F1 over 0.05 to 0.95 in steps of 0.02. These thresholds differ from the recommendation confidence gates.

Intervals are an exploratory paired bootstrap with 2,000 draws of 64 customer partitions with replacement, seed 830. Customers never split across buckets. This measures variability across groups under a fixed trained model and dates. It does not account for training seed uncertainty, seasonality, repeated analysis or selecting a particular metric. The earlier frozen switching probe belongs to the archived original study. The latest channel component uses the transition likelihood. Its probability of switching is one minus the probability of staying.

