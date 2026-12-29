# Four-class action study

The joint goal is at least 90% accuracy and 90% unweighted macro F1 on the same predictions across all eligible decisions. Each includes the next View, Cart, Purchase or seven days without activity. Channel simulations are excluded.

Refit the existing A-v6 Transformer and matched GRU from scratch on November 1–5 and 13–14, using customer buckets 0–47. The first five days have a very different fraction of cart anchors than the later days. Include later examples to give the model experience with that mix. Use buckets 48–63 on November 13–14 only for internal calibration. This is a concurrent group holdout, not a future validation period. Past online aggregates remain available as in the original study. All development outcomes close before November 22.

Use seed 917 and five passes with weighted cross-entropy [1, 3.4, 2.65, 2.55]. On each epoch's group holdout fit the earlier stage-offset procedure maximizing accuracy plus macro F1. Keep the epoch with the highest sum after adjustment, breaking ties toward earlier epochs. Record raw argmax and adjusted scores for both networks. The adjusted Transformer is primary. Lock before scoring.

Repeat November 22–23 and December 22–23 on all original rows against archived decisions including the earlier joint rule. They were previously inspected. Also check December 13–14, a previously unscored window, against the original Transformer and its joint rule, with seven days of follow-up. No December labels enter training, calibration or selection. Compute paired percentile intervals by resampling 64 customer buckets 2,000 times. All comparisons with earlier training recipes reflect both data and fitting changes.
