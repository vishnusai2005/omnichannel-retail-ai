# Action prediction against the requested targets

Each row uses all eligible decisions. The targets are 93% accuracy and 89% macro F1 on the same predictions. Both months are previously reported benchmarks.

| Month | Rule | Decisions | Accuracy | Macro F1 | Cart F1 | Meets both |
|---|---|---:|---:|---:|---:|---|
| November | Majority | 595,747 | 73.58% | 21.19% | 0.00% | No |
| November | Standard | 595,747 | 70.99% | 49.91% | 25.43% | No |
| November | Joint | 595,747 | 72.33% | 50.91% | 29.55% | No |
| November | Accuracy only | 595,747 | 74.90% | 41.18% | 18.74% | No |
| December | Majority | 951,223 | 71.43% | 20.83% | 0.00% | No |
| December | Standard | 951,223 | 69.83% | 50.99% | 24.93% | No |
| December | Joint | 951,223 | 71.66% | 51.86% | 29.67% | No |
| December | Accuracy only | 951,223 | 73.07% | 41.41% | 18.11% | No |

The majority rule always predicts View. At prevalence p its accuracy equals p and four-class macro F1 equals 2p / (1+p) / 4. With all four classes present it cannot reach 25% macro F1.

The two extra rules use the same frozen Transformer. They adjust class scores separately after views, cart additions and purchases. November 13–14 supplied all fitting data. Joint gives accuracy and macro F1 equal weight. Accuracy only measures the cost of focusing solely on correct decisions. No labels were removed or merged. Neither rule changes the deployed model.

## Simulated switches

The simulator keeps an online channel with probability 0.52 before redrawing. Store persistence is 0.40 and the redraw returns to store with at least 0.03 probability. Thus even the highest conditional switch probability is at most 0.60 × 0.97 = 0.582. With fresh independent draws, population precision cannot exceed this value using visible context. Even granting perfect recall, population switch F1 cannot exceed 2 × 0.582 / 1.582 ≈ 73.58%. This is a loose population bound, separate from the observed action results.

[Decision rules](../experiments/targets/locked.json) · [Study design](../experiments/targets/plan.md) · [Class scores](targets.csv)
