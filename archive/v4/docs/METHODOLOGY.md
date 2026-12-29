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

The repeat study leaves the original November splits, action labels, channel draws and eligible rows unchanged. The original test results were known before development. This is a repeated benchmark. A future month with no prior analysis would be needed for independent confirmation. Neither weights nor operating points use the November 22–23 targets. The original and previous results are in archive/v1 and archive/v3.

### Additional history

The aligned files in data/v2 carry 16 extra values at the decision point. Twelve summarise events in the ongoing visit, earlier interactions with the same product, recent action and item recency. Each counter is read before it is incremented. Four describe item traffic, cart rate, purchase rate and price relative to prior prices across customers. For a decision in UTC six-hour block b, use only blocks [b−4, b). Early November histories truncate at midnight on November 1. The item statistics are rolling observed events, including earlier days of validation or testing when available at prediction time. They use no future target aggregates.

For n events, c carts, p purchases and total price s, the four transformations are log(1+n)/8, 6(c+1)/(n+20), 20(p+0.25)/(n+20) and the clipped log of (current price+1)(n+1)/(s+current price+n+1). Missing histories yield a neutral price ratio. Numeric cohort checks compare each anchor time, event identity and hashed product with its original row. Additional tests perturb later inputs and verify that the current block is excluded from product features. The 768 serving histories receive the same additional values in PostgreSQL journey_context.

### What changed in this study

The new files in data/v4 add 24 values per decision. Twelve summarise prior activity, including gaps between active dates, outcomes of earlier actions, item repetition over the previous 40 events and the size of the last visit. A prior action counts as an exit if no event followed within an hour. We update the shopper’s counts only when the next event arrives. No later event is needed to derive a feature for the current decision.

The remaining twelve values describe past responses to the same starting action for a product, category or brand. We pool across shoppers, including the current shopper when eligible. Each forecast looks back up to three complete UTC dates. We exclude the last hour of each source date so we can observe the full response window. For example, a forecast on November 23 can use a cart addition at 22:59 on November 22 and its first follow-up within the hour. A cart addition at 23:01 is excluded. These rolling summaries mirror a daily update in service. Model weights and decision rules stay fixed throughout testing.

For each grouping, n counts eligible earlier decisions. The model uses log(1+n)/10 and three smoothed rates. If c, p and e count immediate cart, purchase and no-return outcomes within one hour, the inputs are 4(c+0.5)/(n+10), 4(p+0.2)/(n+10) and (e+2)/(n+10). Those summaries describe historical activity. The target still covers seven days.

### Model and loss

The Transformer has one pre-normalised block with width 24, two attention heads, a feed-forward width of 64 and at most eight visible events. The action, product, category and brand embeddings receive fixed weights of 2, 0.08, 0.25 and 0.2. The last representation, numeric inputs, 40 summaries and current action feed two GELU layers of widths 96 and 48. The action head predicts a view, cart addition, purchase or inactivity. Editing a simulated offer at inference leaves these scores unchanged.

The simulated head learns a distribution over three possible destinations for each combination of starting channel, availability and discount endpoint. The three availability states are no nearby stock, nearby stock without pickup, and nearby stock with pickup. The eligible discount scaled to [0,1] blends the two endpoint distributions. A linear projection of the shared representation contributes a correction scaled by 0.01 to the log probabilities. Although these inputs reflect the simulator design, training learns all 18 distributions from scratch. Switch probability is one minus the calibrated probability of staying. The loss adds channel cross-entropy and half the binary switch loss to weighted action cross-entropy. Both channel terms exclude inactivity.

### Validation and fairness

We trained two configurations for four epochs with AdamW, weight decay 0.015, norm clipping at 1, batches of 4,096 and learning rates of 0.004, 0.003, 0.0015 and 0.0006. Transition parameters use six times each rate. We initialise with seed 317 and shuffle with 303 plus the zero-based epoch. Both variants omit weekday, weekend, tenure and month progress. In action order, v4 uses weights of 1, 4.6, 3.4 and 3.75. The second variant uses 1, 5.1, 3.15 and 3.35 and drops additional counts and gap measures.

A ranks checkpoints by 75% action macro F1 and 25% accuracy. B uses 45% action macro F1, 15% accuracy, 10% channel macro F1 and 15% average precision each for any switch and online-to-store switches. Validation selected v4 in both cases. The matched GRUs replace attention with a recurrent layer. Six further B models remove inventory, offers, time features, behavioural summaries, current channel or the new 24 features. The switch calculation still needs the actual starting channel to determine whether the predicted destination would be a change.

We retained the fitted original models and the previous Transformer and GRU. The original models had different features and training budgets. Each of 26 evaluations checked row order against the same labels. The saved rules and checkpoint hashes are in experiments/v4/locked.json. Repeated use of validation for selection and calibration can overfit those dates.

### Probability and decision rules

The primary action comparison uses the maximum-probability class. A secondary rule fits three additive class offsets on validation logits by coordinate search, with the view offset fixed to zero. Two passes use grid spacings 0.10 and 0.05, each with 20 steps either side. We apply the same procedure to every model and report adjusted F1 separately. Probability bars, ECE, recommendations and explanations retain calibrated probabilities.

Average precision summarises the precision-recall curve without choosing a cutoff. Reported switch F1 uses validation F1 cutoffs from 0.05 through 0.95 in steps of 0.02. We also report 0.50 and the threshold that maximises validation balanced accuracy on a 0.01 grid. The app’s switch flag uses balanced accuracy. This is a decision policy, separate from the ranking model. A lower alert rate can cost recall. No threshold is a real offer policy.


Macro precision, recall and F1 average classes without weighting. Balanced accuracy equals macro recall. PR area uses one-vs-rest average precision. ROC area also uses one-vs-rest macro averaging. Brier sums squared probability errors per row, then averages. Top two uses the two largest class scores. Latency is a warmed 100-call mean on CPU, one example per call. Time for database, explanation and HTTP work is excluded. Test throughput includes streaming. Temperature minimises validation NLL between 0.3 and 5 for each learned head. Frequency baselines use their native probabilities. Switch thresholds maximise validation F1 over 0.05 to 0.95 in steps of 0.02. These thresholds differ from the recommendation confidence gates.

Intervals are an exploratory paired bootstrap with 2,000 draws of 64 customer partitions with replacement, seed 830. Customers never split across buckets. This measures variability across groups under a fixed trained model and dates. It does not account for training seed uncertainty, seasonality, repeated analysis or selecting a particular metric. The earlier frozen switching probe belongs to the archived original study. The revised model trains its channel scores directly with an additional binary term.

