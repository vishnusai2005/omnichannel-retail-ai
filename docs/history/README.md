# What to collect next

The experiment predicts the next recorded view, cart addition, purchase or seven days of inactivity. New interaction events enrich the history only. They must never displace the original outcome in the target sequence.

[Collection checklist](retail_signals.csv) lists the specific fields, timing rules and errors to track. The entries are proposed data requests. None of these additional event feeds were used to train or score the model.

## How to join the data

Use the same retailer and the same pseudonymous customer and item identifiers. A different store’s checkout activity cannot be linked to these shoppers by a matching number. Keep an event ID, the time the event happened and the time it became available to the prediction service. Convert both timestamps to UTC. Keep an explicit missing indicator when a feed is unavailable.

For a forecast immediately after a recorded action at time t, the original action is visible. For each separate source require event_time < t and recorded_at < t. When time precision is coarse, omit simultaneous external events unless the original ingestion order is independently known. For catalogue data, join the latest effective snapshot available at that time. Never fill gaps from a later snapshot.

For example, if a checkout start happened at 10:01 and arrived at 10:04, a 10:03 forecast cannot use it. A 10:05 forecast can use it if it is still relevant. Do not infer a checkout start from a later order. Do not copy a cart total or session duration backwards from its final state.

## Evaluation after collection

1. Collect comparable training, calibration and later evaluation periods with complete seven-day follow-up. Audit outages and changes in tracking separately. Keep the existing eligible decision population and record any lost coverage.
2. Compare the existing model with one new feed at a time on identical decisions. Keep all classes. Report aggregate and per-class precision, recall, F1, false alerts and missed cases. Check separately for new and returning shoppers.
3. Choose settings on calibration only. Lock the model, class rule and target before opening a later period. Test whether both accuracy and four-class macro F1 exceed 90% on every eligible forecast taken together. Confidence filtering would change the question.
4. Assess whether a retail intervention helps with a controlled pilot. A purchase prediction alone does not establish incremental revenue.

## Data references

The [multi-category store dataset](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store) is published by [REES46](https://rees46.com/en/datasets). The [Google ecommerce measurement guide](https://developers.google.com/analytics/devguides/collection/ga4/ecommerce) gives examples of cart removal, cart viewing, promotion and checkout events. The collection checklist can be implemented in existing logs. It does not require using Google Analytics.
